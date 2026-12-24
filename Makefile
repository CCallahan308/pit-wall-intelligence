.PHONY: help install ingest build train test cov lint typecheck format dbt-test dbt app api mlflow-ui notebook retrospective monaco sensitivity explain bench reproduce clean readme-metrics snowflake-load dbt-snowflake

# Pass .env to uv when it exists (Snowflake credentials live there, never in git).
ENV_FILE := $(wildcard $(CURDIR)/.env)
UV_RUN := uv run $(if $(ENV_FILE),--env-file $(ENV_FILE),)

help:
	@echo "Pit Wall Intelligence — make targets"
	@echo "  install  : install dependencies via uv"
	@echo "  ingest   : 2021 via FastF1 mirror (no account) + 2023/2024 via OpenF1"
	@echo "  build    : dbt deps + full dbt pipeline (DuckDB)"
	@echo "  train    : train + validate models, write docs/metrics.json, refresh generated doc blocks"
	@echo "  retrospective : simulator benchmark on every race + 3 write-ups (after train)"
	@echo "  monaco   : Monaco 2024 write-up numbers + render (after retrospective)"
	@echo "  snowflake-load : export raw laps to parquet and load PITWALL.RAW.LAPS"
	@echo "  dbt-snowflake  : dbt deps + source freshness + dbt build --target snowflake"
	@echo "  test     : run pytest (offline; no network, no warehouse needed)"
	@echo "  cov      : pytest with the CI coverage gate"
	@echo "  dbt-test : run dbt tests (needs a built warehouse)"
	@echo "  lint     : ruff check + ruff format --check (same as CI)"
	@echo "  typecheck: mypy (same as CI)"
	@echo "  format   : ruff format + ruff check --fix"
	@echo "  app      : launch Streamlit"
	@echo "  api      : launch FastAPI on :8000"
	@echo "  clean    : remove caches and build artifacts"

install:
	uv sync --locked --extra dev

# FastF1 live-timing needs an F1 account for recent seasons, so 2021 comes from
# FastF1's public mirror (--mirror-only) and 2023/2024 from the OpenF1 API.
ingest:
	uv run python scripts/ingest_seasons.py --start 2021 --end 2021 --mirror-only
	uv run python -m pitwall.ingest.openf1_client --year 2023
	uv run python -m pitwall.ingest.openf1_client --year 2024

build:
	cd dbt && uv run dbt deps
	cd dbt && uv run dbt build --threads 1

train:
	uv run python scripts/train_and_validate.py
	uv run python scripts/render_readme_metrics.py

readme-metrics:
	uv run python scripts/render_readme_metrics.py

snowflake-load:
	$(UV_RUN) python scripts/load_snowflake.py all

dbt-snowflake:
	cd dbt && $(UV_RUN) dbt deps
	cd dbt && $(UV_RUN) dbt source freshness --target snowflake
	cd dbt && $(UV_RUN) dbt build --target snowflake

notebook:
	uv run python scripts/build_notebook.py

mlflow-ui:
	uv run mlflow ui --backend-store-uri file:./data/processed/mlruns --port 5000

retrospective:
	uv run python scripts/race_retrospective.py
	uv run python scripts/render_readme_metrics.py

monaco:
	uv run python scripts/monaco_2024_study.py
	uv run python scripts/render_undercut_writeup.py --writeup monaco_2024

sensitivity:
	uv run python scripts/sensitivity_analysis.py

explain:
	uv run python scripts/explain_undercut.py

bench:
	uv run python scripts/bench_api.py

reproduce: ingest build train sensitivity retrospective monaco explain bench notebook
	@echo "All artifacts regenerated."

# Offline: the suite never touches the network (warehouse-backed tests skip
# when data/processed/pitwall.duckdb is absent).
test:
	uv run pytest tests/ -v

# Same flags and thresholds as .github/workflows/ci.yml.
cov:
	uv run pytest tests/ -v --tb=short --cov=src/pitwall --cov=api --cov-fail-under=60

dbt-test:
	cd dbt && uv run dbt test --threads 1

# Same paths as CI.
lint:
	uv run ruff check src tests app scripts api
	uv run ruff format --check src tests app scripts api

# mypy targets come from [tool.mypy] files in pyproject.toml.
typecheck:
	uv run mypy

format:
	uv run ruff format src tests app scripts api
	uv run ruff check --fix src tests app scripts api

app:
	uv run streamlit run app/streamlit_app.py

api:
	uv run uvicorn api.main:app --reload --port 8000

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	rm -rf dbt/target dbt/logs dbt/dbt_packages
	find . -type d -name __pycache__ -exec rm -rf {} +
