# Running the dbt project on Snowflake

DuckDB stays the default target. Snowflake is a second, optional target that
builds the same models from the same raw lap data. CI runs on DuckDB only.

| File | Purpose |
|---|---|
| `docs/snowflake/setup.sql` | Warehouse, resource monitor, database, schemas, role, service user |
| `scripts/load_snowflake.py` | Export raw laps from DuckDB to parquet, then `PUT` + `COPY INTO RAW.LAPS` |
| `dbt/profiles.yml` → `snowflake` | dbt target; every value comes from an environment variable |
| `dbt/models/staging/sources.yml` | `raw.laps` source with a freshness check (Snowflake only) |
| `docs/snowflake/credits_used.sql` | Credits used, from Snowflake's metering and query history |
| `.github/workflows/snowflake.yml` | Manual (`workflow_dispatch`) cloud build from GitHub Actions secrets |

## 1. Account

Sign up for a Snowflake trial and pick a region close to you, for example
AWS US East (Ohio), `us-east-2`. Note the account identifier
(`<orgname>-<account_name>`, shown under your name → Account → View account
details).

## 2. Key pair for the service user

Snowflake is retiring password-only sign-in for service users, so the dbt user
authenticates with a key pair. Keep the private key outside the repository.

```bash
mkdir -p ~/.snowflake && cd ~/.snowflake
openssl genrsa 2048 | openssl pkcs8 -topk8 -v2 aes-256-cbc -inform PEM -out pitwall_rsa_key.p8   # asks for a passphrase
openssl rsa -in pitwall_rsa_key.p8 -pubout -out pitwall_rsa_key.pub
# Fingerprint, to compare with DESC USER's RSA_PUBLIC_KEY_FP after setup:
openssl rsa -pubin -in pitwall_rsa_key.pub -outform DER | openssl dgst -sha256 -binary | openssl enc -base64
```

## 3. Warehouse, guardrails, role, user

Open `docs/snowflake/setup.sql` in a Snowsight worksheet. Paste the body of
`pitwall_rsa_key.pub` (without the `BEGIN`/`END` lines) into `RSA_PUBLIC_KEY`,
then run the whole script as `ACCOUNTADMIN`. In Snowsight, select all and
press Ctrl+Shift+Enter (Run All): Ctrl+Enter runs only the statement under the
cursor.

**Check the warehouse type.** Newer accounts create *adaptive* warehouses by
default. An adaptive warehouse ignores `WAREHOUSE_SIZE` and `AUTO_SUSPEND` and
leaves the resource monitor detached, so the cost guardrails below would not
apply. `setup.sql` sets `WAREHOUSE_TYPE = STANDARD` for that reason. Confirm the
last result of the script shows type `STANDARD`, size `X-Small`,
`auto_suspend` 60 and `resource_monitor` `PITWALL_RM`. Run that check as
`ACCOUNTADMIN`: other roles see `resource_monitor` as null.

Cost guardrails it creates:

| Guardrail | Setting |
|---|---|
| Warehouse size | `XSMALL` (the smallest) |
| Idle suspend | `AUTO_SUSPEND = 60` seconds |
| Runaway query stop | `STATEMENT_TIMEOUT_IN_SECONDS = 600` |
| Resource monitor `PITWALL_RM` | 5 credits / month: notify at 75 %, `SUSPEND` at 90 %, `SUSPEND_IMMEDIATE` at 100 % |

## 4. Environment variables

Set these in your shell, or put them in `.env` at the repository root (it is
gitignored; the Makefile passes it to `uv run` when it exists):

```bash
SNOWFLAKE_ACCOUNT=<orgname>-<account_name>
SNOWFLAKE_USER=PITWALL_DBT
SNOWFLAKE_PRIVATE_KEY_PATH=/absolute/path/to/.snowflake/pitwall_rsa_key.p8   # absolute; dbt does not expand ~
SNOWFLAKE_PRIVATE_KEY_PASSPHRASE=<passphrase from step 2>
# Optional, these are the defaults:
SNOWFLAKE_ROLE=PITWALL_DBT_ROLE
SNOWFLAKE_WAREHOUSE=PITWALL_WH
SNOWFLAKE_DATABASE=PITWALL
SNOWFLAKE_SCHEMA=ANALYTICS
SNOWFLAKE_RAW_SCHEMA=RAW
```

## 5. Load the raw laps

Needs the local ingest (`data/raw/laps/`) to exist.

```bash
make snowflake-load            # export to data/export/laps.parquet, PUT, COPY INTO PITWALL.RAW.LAPS
```

The loader refuses to load into a non-empty `RAW.LAPS` unless you pass
`--replace` (`uv run python scripts/load_snowflake.py all --replace`), and
fails if the loaded row count differs from the parquet row count.

## 6. Build

```bash
make dbt-snowflake             # dbt deps, source freshness, dbt build --target snowflake
```

## 7. Record the cost

Wait about 3 hours (Snowflake's usage views lag), then run
`docs/snowflake/credits_used.sql` as `ACCOUNTADMIN` (or as the dbt role, if you
ran the optional `IMPORTED PRIVILEGES` grant in `setup.sql`). Put the 7-day credit total
and the date in the README's Snowflake section. Take screenshots of the query
history and the dbt run before the trial ends.

## 8. Optional: cloud run on GitHub Actions

Add these repository secrets (Settings → Secrets and variables → Actions):
`SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER`, `SNOWFLAKE_PRIVATE_KEY` (the full PEM
text of `pitwall_rsa_key.p8`) and `SNOWFLAKE_PRIVATE_KEY_PASSPHRASE`. Then run
the **Snowflake dbt build** workflow from the Actions tab. It expects
`RAW.LAPS` to be loaded already, because raw data is not stored in the
repository.

## Portability changes made for Snowflake

| DuckDB-only construct | Replacement (works on both) |
|---|---|
| `read_parquet(...)` in `stg_laps` | Jinja branch on `target.type`; Snowflake reads `source('raw', 'laps')` |
| `quantile_cont(x, 0.10)` aggregate | `percentile_cont(0.10) within group (order by x)` |
| `quantile_cont(...) over (... rows between 5 preceding and 5 following)` | Self-join on lap sequence ± 5, then `percentile_cont` aggregate (Snowflake's `percentile_cont` window form allows no `ORDER BY` or frame) |
| Named `window w as (...)` | Inline window specs |
| `position('5' in s)` | `{{ dbt.position(...) }}` cross-database macro |

On the DuckDB target these changes produce identical `fact_lap`,
`fact_stint` and `fact_pit_stop` tables (checked row-for-row against the
previous SQL on a synthetic two-season dataset).
