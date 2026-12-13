.PHONY: help install ingest build train test lint format dbt app api mlflow-ui notebook retrospective sensitivity explain bench reproduce clean readme-metrics snowflake-load dbt-snowflake

# Pass .env to uv when it exists (Snowflake credentials live there, never in git).
ENV_FILE := $(wildcard $(CURDIR)/.env)
UV_RUN := uv run $(if $(ENV_FILE),--env-file $(ENV_FILE),)

help:
	@echo "Pit Wall Intelligence — make targets"
	@echo "  install  : install dependencies via uv"
	@echo "  ingest   : pull FastF1 data for the current season"
	@echo "  build    : run the full dbt pipeline (DuckDB)"
	@echo "  train    : train + validate models, write docs/metrics.json, refresh README table"
	@echo "  snowflake-load : export raw laps to parquet and load PITWALL.RAW.LAPS"
	@echo "  dbt-snowflake  : dbt deps + source freshness + dbt build --target snowflake"
	@echo "  test     : run pytest + dbt tests"
	@echo "  lint     : ruff + mypy"
	@echo "  format   : ruff format"
	@echo "  app      : launch Streamlit"
	@echo "  api      : launch FastAPI on :8000"
	@echo "  clean    : remove caches and build artifacts"

install:
	uv sync --extra dev

ingest:
	uv run python -m pitwall.ingest.fastf1_client --year 2024 --all

build:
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

sensitivity:
	uv run python scripts/sensitivity_analysis.py

explain:
	uv run python scripts/explain_undercut.py

bench:
	uv run python scripts/bench_api.py

reproduce: build train sensitivity retrospective explain bench notebook
	@echo "All artifacts regenerated."

test:
	uv run pytest tests/ -v
	cd dbt && uv run dbt test --threads 1

lint:
	uv run ruff check src/ tests/
	uv run mypy src/

format:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

app:
	uv run streamlit run app/streamlit_app.py

api:
	uv run uvicorn api.main:app --reload --port 8000

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	rm -rf dbt/target dbt/logs dbt/dbt_packages
	find . -type d -name __pycache__ -exec rm -rf {} +
