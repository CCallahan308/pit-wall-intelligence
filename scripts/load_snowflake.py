"""Export raw lap parquet from DuckDB and load it into Snowflake RAW.LAPS.

Two steps, run separately or together:

    uv run python scripts/load_snowflake.py export          # DuckDB -> data/export/laps.parquet
    uv run python scripts/load_snowflake.py load            # PUT + COPY INTO RAW.LAPS
    uv run python scripts/load_snowflake.py load --replace  # truncate RAW.LAPS first

`export` needs no Snowflake account. `load` reads its connection settings from
the same environment variables as the dbt `snowflake` target (see
docs/snowflake/README.md). Credentials are never read from or written to files
in the repository.

Load behaviour:
  * RAW.LAPS is created if it does not exist.
  * If RAW.LAPS already holds rows, `load` stops unless --replace is given.
    This prevents a second run from silently doubling every lap.
  * COPY INTO uses ON_ERROR = ABORT_STATEMENT, so one bad row fails the load.
  * After the load, the table row count must equal the exported parquet row
    count, or the script exits non-zero.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_LAPS_DIR = PROJECT_ROOT / "data" / "raw" / "laps"
RAW_LAPS_PATTERN = "year=*/round=*/session=*.parquet"
DEFAULT_EXPORT_PATH = PROJECT_ROOT / "data" / "export" / "laps.parquet"
TABLE_NAME = "LAPS"
QUERY_TAG = "pitwall_load"

# (parquet column, DuckDB export type, Snowflake column type).
# Time columns are nanosecond integers (pandas timedelta64[ns] in parquet);
# stg_laps divides them by 1e9. Keep this list in step with stg_laps.sql.
RAW_LAP_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("Year", "INTEGER", "INTEGER"),
    ("Round", "INTEGER", "INTEGER"),
    ("SessionType", "VARCHAR", "VARCHAR"),
    ("CircuitName", "VARCHAR", "VARCHAR"),
    ("Driver", "VARCHAR", "VARCHAR"),
    ("Team", "VARCHAR", "VARCHAR"),
    ("LapNumber", "DOUBLE", "FLOAT"),
    ("Stint", "DOUBLE", "FLOAT"),
    ("Compound", "VARCHAR", "VARCHAR"),
    ("TyreLife", "DOUBLE", "FLOAT"),
    ("LapTime", "BIGINT", "NUMBER(38,0)"),
    ("Sector1Time", "BIGINT", "NUMBER(38,0)"),
    ("Sector2Time", "BIGINT", "NUMBER(38,0)"),
    ("Sector3Time", "BIGINT", "NUMBER(38,0)"),
    ("PitInTime", "BIGINT", "NUMBER(38,0)"),
    ("PitOutTime", "BIGINT", "NUMBER(38,0)"),
    ("TrackStatus", "VARCHAR", "VARCHAR"),
    ("Deleted", "BOOLEAN", "BOOLEAN"),
    ("Position", "DOUBLE", "FLOAT"),
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]{0,254}$")


class ConfigError(ValueError):
    """Raised when a required setting is missing or malformed."""


@dataclass(frozen=True)
class SnowflakeSettings:
    account: str
    user: str
    private_key_path: Path
    private_key_passphrase: str | None
    role: str
    warehouse: str
    database: str
    raw_schema: str

    @property
    def table(self) -> str:
        return f"{self.database}.{self.raw_schema}.{TABLE_NAME}"


# ============================================================
# Pure helpers (unit-tested in tests/test_load_snowflake.py)
# ============================================================


def validate_identifier(value: str, name: str) -> str:
    """Return value if it is a plain unquoted Snowflake identifier, else raise.

    Identifiers are interpolated into SQL, so only [A-Za-z0-9_$] is accepted.
    """
    if not _IDENTIFIER.fullmatch(value):
        raise ConfigError(f"{name}={value!r} is not a plain Snowflake identifier")
    return value


def read_settings(env: Mapping[str, str]) -> SnowflakeSettings:
    """Build settings from environment variables. Missing required values raise."""

    def required(key: str) -> str:
        value = env.get(key, "").strip()
        if not value:
            raise ConfigError(f"environment variable {key} is not set")
        return value

    def optional(key: str, default: str) -> str:
        return env.get(key, "").strip() or default

    key_path = Path(required("SNOWFLAKE_PRIVATE_KEY_PATH")).expanduser()
    passphrase = env.get("SNOWFLAKE_PRIVATE_KEY_PASSPHRASE") or None
    return SnowflakeSettings(
        account=required("SNOWFLAKE_ACCOUNT"),
        user=required("SNOWFLAKE_USER"),
        private_key_path=key_path,
        private_key_passphrase=passphrase,
        role=validate_identifier(optional("SNOWFLAKE_ROLE", "PITWALL_DBT_ROLE"), "SNOWFLAKE_ROLE"),
        warehouse=validate_identifier(
            optional("SNOWFLAKE_WAREHOUSE", "PITWALL_WH"), "SNOWFLAKE_WAREHOUSE"
        ),
        database=validate_identifier(
            optional("SNOWFLAKE_DATABASE", "PITWALL"), "SNOWFLAKE_DATABASE"
        ),
        raw_schema=validate_identifier(
            optional("SNOWFLAKE_RAW_SCHEMA", "RAW"), "SNOWFLAKE_RAW_SCHEMA"
        ),
    )


def _sql_string(value: str) -> str:
    """Quote a value as a SQL string literal. Callers pass POSIX paths (no backslashes)."""
    return "'" + value.replace("'", "''") + "'"


def export_sql(source_glob: str, out_path: str) -> str:
    """DuckDB statement that writes the raw lap columns to one parquet file."""
    cols = ",\n    ".join(f"cast({c} as {t}) as {c}" for c, t, _ in RAW_LAP_COLUMNS)
    return (
        f"copy (\n  select\n    {cols}\n"
        f"  from read_parquet({_sql_string(source_glob)}, hive_partitioning = true,"
        f" union_by_name = true)\n"
        f") to {_sql_string(out_path)} (format parquet)"
    )


def create_table_sql(table: str) -> str:
    """Snowflake DDL for RAW.LAPS, plus load-audit columns."""
    cols = ",\n  ".join(f"{c.upper()} {sf}" for c, _, sf in RAW_LAP_COLUMNS)
    return (
        f"create table if not exists {table} (\n  {cols},\n"
        "  _LOADED_AT TIMESTAMP_LTZ,\n  _SOURCE_FILE VARCHAR\n)"
    )


def copy_sql(table: str) -> str:
    """COPY INTO from the table stage, mapping parquet fields by exact name.

    _LOADED_AT takes METADATA$START_SCAN_TIME; dbt source freshness reads it.
    """
    targets = ", ".join([*(c.upper() for c, _, _ in RAW_LAP_COLUMNS), "_LOADED_AT", "_SOURCE_FILE"])
    exprs = ",\n    ".join(
        [
            *(f'$1:"{c}"::{sf}' for c, _, sf in RAW_LAP_COLUMNS),
            "METADATA$START_SCAN_TIME",
            "METADATA$FILENAME",
        ]
    )
    stage = _table_stage(table)
    return (
        f"copy into {table} ({targets})\nfrom (\n  select\n    {exprs}\n  from {stage}\n)\n"
        "file_format = (type = parquet)\non_error = abort_statement\nforce = true"
    )


def put_sql(local_file: Path, table: str) -> str:
    """PUT the exported file to the table's internal stage."""
    uri = "file://" + local_file.resolve().as_posix()
    return f"put {_sql_string(uri)} {_table_stage(table)} auto_compress = false overwrite = true"


def _table_stage(table: str) -> str:
    db, schema, name = table.split(".")
    return f"@{db}.{schema}.%{name}"


# ============================================================
# Side-effecting steps
# ============================================================


def export_laps(out_path: Path) -> int:
    """Write data/raw/laps/**.parquet to one parquet file. Returns the row count."""
    import duckdb

    if not any(RAW_LAPS_DIR.glob(RAW_LAPS_PATTERN)):
        raise FileNotFoundError(f"no raw lap parquet under {RAW_LAPS_DIR}; run the ingest first")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        con.execute(
            export_sql(f"{RAW_LAPS_DIR.as_posix()}/{RAW_LAPS_PATTERN}", out_path.as_posix())
        )
        row = con.execute(
            f"select count(*) from read_parquet({_sql_string(out_path.as_posix())})"
        ).fetchone()
    n_rows = int(row[0]) if row else 0
    if n_rows == 0:
        raise RuntimeError(f"export wrote 0 rows to {out_path}")
    return n_rows


def load_laps(settings: SnowflakeSettings, parquet_path: Path, replace: bool) -> int:
    """PUT + COPY INTO RAW.LAPS. Returns the table row count after the load."""
    import duckdb
    import snowflake.connector

    if not parquet_path.is_file():
        raise FileNotFoundError(f"{parquet_path} not found; run the export step first")
    if not settings.private_key_path.is_file():
        raise FileNotFoundError(f"private key not found at {settings.private_key_path}")
    with duckdb.connect() as con:
        row = con.execute(
            f"select count(*) from read_parquet({_sql_string(parquet_path.as_posix())})"
        ).fetchone()
    expected = int(row[0]) if row else 0

    with (
        snowflake.connector.connect(
            account=settings.account,
            user=settings.user,
            authenticator="SNOWFLAKE_JWT",
            private_key_file=str(settings.private_key_path),
            private_key_file_pwd=settings.private_key_passphrase,
            role=settings.role,
            warehouse=settings.warehouse,
            database=settings.database,
            schema=settings.raw_schema,
            login_timeout=60,
            network_timeout=300,
            session_parameters={"QUERY_TAG": QUERY_TAG, "STATEMENT_TIMEOUT_IN_SECONDS": 900},
        ) as conn,
        conn.cursor() as cur,
    ):
        # setup.sql creates RAW and hands it to the dbt role. The role has no
        # CREATE SCHEMA on the database, so even "create schema if not exists"
        # fails; just select the schema, which errors clearly if it is missing.
        cur.execute(f"use schema {settings.database}.{settings.raw_schema}")
        cur.execute(create_table_sql(settings.table))
        existing = _scalar(cur, f"select count(*) from {settings.table}")
        if existing and not replace:
            raise RuntimeError(
                f"{settings.table} already has {existing:,} rows; rerun with --replace to reload"
            )
        if existing:
            cur.execute(f"truncate table {settings.table}")
        cur.execute(put_sql(parquet_path, settings.table))
        cur.execute(copy_sql(settings.table))
        _print_copy_result(cur)
        loaded = _scalar(cur, f"select count(*) from {settings.table}")

    if loaded != expected:
        raise RuntimeError(f"row count mismatch: parquet {expected:,}, {settings.table} {loaded:,}")
    return loaded


def _scalar(cur: Any, sql: str) -> int:
    cur.execute(sql)
    row = cur.fetchone()
    return int(row[0]) if row else 0


def _print_copy_result(cur: Any) -> None:
    names = [d[0].lower() for d in cur.description]
    for row in cur.fetchall():
        rec = dict(zip(names, row, strict=False))
        print(
            f"  COPY {rec.get('file', '?')}: status={rec.get('status')} "
            f"rows_loaded={rec.get('rows_loaded')} errors={rec.get('errors_seen')}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "load", "all"):
        p = sub.add_parser(name)
        p.add_argument("--file", type=Path, default=DEFAULT_EXPORT_PATH, help="parquet path")
        if name != "export":
            p.add_argument("--replace", action="store_true", help="truncate RAW.LAPS first")
    args = parser.parse_args(argv)

    try:
        if args.command in ("export", "all"):
            n = export_laps(args.file)
            print(f"[OK] exported {n:,} lap rows to {args.file}")
        if args.command in ("load", "all"):
            settings = read_settings(os.environ)
            n = load_laps(settings, args.file, replace=args.replace)
            print(f"[OK] {settings.table} now holds {n:,} rows")
    except (ConfigError, FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
