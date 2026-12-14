"""Tests for scripts/load_snowflake.py. No Snowflake account is needed."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "load_snowflake", ROOT / "scripts" / "load_snowflake.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["load_snowflake"] = module
    spec.loader.exec_module(module)
    return module


ls = _load_module()

BASE_ENV = {
    "SNOWFLAKE_ACCOUNT": "abc12345.us-east-2.aws",
    "SNOWFLAKE_USER": "PITWALL_DBT",
    "SNOWFLAKE_PRIVATE_KEY_PATH": "~/keys/rsa_key.p8",
}


def test_read_settings_defaults():
    s = ls.read_settings(BASE_ENV)
    assert s.role == "PITWALL_DBT_ROLE"
    assert s.warehouse == "PITWALL_WH"
    assert s.table == "PITWALL.RAW.LAPS"
    assert s.private_key_passphrase is None
    assert not str(s.private_key_path).startswith("~")


@pytest.mark.parametrize("missing", sorted(BASE_ENV))
def test_read_settings_missing_required(missing):
    env = {k: v for k, v in BASE_ENV.items() if k != missing}
    with pytest.raises(ls.ConfigError, match=missing):
        ls.read_settings(env)


def test_read_settings_blank_required_is_missing():
    with pytest.raises(ls.ConfigError, match="SNOWFLAKE_USER"):
        ls.read_settings({**BASE_ENV, "SNOWFLAKE_USER": "   "})


@pytest.mark.parametrize("bad", ["PITWALL; drop table x", "pit-wall", '"PITWALL"', "1DB", ""])
def test_validate_identifier_rejects_unsafe(bad):
    with pytest.raises(ls.ConfigError):
        ls.validate_identifier(bad, "X")


def test_read_settings_rejects_unsafe_database():
    with pytest.raises(ls.ConfigError, match="SNOWFLAKE_DATABASE"):
        ls.read_settings({**BASE_ENV, "SNOWFLAKE_DATABASE": "PITWALL; drop database x"})


def test_create_table_sql_has_every_column_and_audit_fields():
    sql = ls.create_table_sql("PITWALL.RAW.LAPS")
    for name, _, sf_type in ls.RAW_LAP_COLUMNS:
        assert f"{name.upper()} {sf_type}" in sql
    assert "_LOADED_AT TIMESTAMP_LTZ" in sql
    assert sql.startswith("create table if not exists PITWALL.RAW.LAPS")


def test_copy_sql_maps_by_exact_parquet_name():
    sql = ls.copy_sql("PITWALL.RAW.LAPS")
    assert '$1:"LapTime"::NUMBER(38,0)' in sql
    assert '$1:"Deleted"::BOOLEAN' in sql
    assert "METADATA$START_SCAN_TIME" in sql
    assert "from @PITWALL.RAW.%LAPS" in sql
    assert "on_error = abort_statement" in sql
    # Target list and select list have the same length.
    n_cols = len(ls.RAW_LAP_COLUMNS) + 2
    target_list = sql.split("(", 1)[1].split(")", 1)[0]
    assert len(target_list.split(",")) == n_cols


def test_put_sql_uses_posix_file_uri(tmp_path):
    f = tmp_path / "laps.parquet"
    sql = ls.put_sql(f, "PITWALL.RAW.LAPS")
    assert sql.startswith(f"put 'file://{f.resolve().as_posix()}' @PITWALL.RAW.%LAPS")
    assert "\\" not in sql


def test_raw_columns_match_stg_laps():
    """Every exported column is one stg_laps reads, so the two cannot drift."""
    stg = (ROOT / "dbt" / "models" / "staging" / "stg_laps.sql").read_text()
    for name, _, _ in ls.RAW_LAP_COLUMNS:
        assert name in stg, f"{name} exported but not used by stg_laps"


def test_export_sql_round_trip(tmp_path):
    src = tmp_path / "laps" / "year=2024" / "round=1"
    src.mkdir(parents=True)
    pd.DataFrame(
        {
            "Year": [2024, 2024],
            "Round": [1, 1],
            "SessionType": ["R", "R"],
            "CircuitName": ["Bahrain Grand Prix"] * 2,
            "Driver": ["VER", "VER"],
            "Team": ["Red Bull Racing"] * 2,
            "LapNumber": [1.0, 2.0],
            "Stint": [1.0, 1.0],
            "Compound": ["SOFT", "SOFT"],
            "TyreLife": [1.0, 2.0],
            "LapTime": pd.to_timedelta([97.284, None], unit="s"),
            "Sector1Time": pd.to_timedelta([31.0, 31.1], unit="s"),
            "Sector2Time": pd.to_timedelta([33.0, 33.1], unit="s"),
            "Sector3Time": pd.to_timedelta([33.284, 33.2], unit="s"),
            "PitInTime": pd.to_timedelta([None, None], unit="s"),
            "PitOutTime": pd.to_timedelta([None, None], unit="s"),
            "TrackStatus": ["1", "12"],
            "Deleted": [False, None],
            "Position": [1.0, 1.0],
        }
    ).to_parquet(src / "session=R.parquet", index=False)
    out = tmp_path / "export" / "laps.parquet"
    out.parent.mkdir()
    glob = (tmp_path / "laps" / "year=*" / "round=*" / "session=*.parquet").as_posix()

    with duckdb.connect() as con:
        con.execute(ls.export_sql(glob, out.as_posix()))
        df = con.execute(f"select * from read_parquet('{out.as_posix()}')").df()

    assert list(df.columns) == [c for c, _, _ in ls.RAW_LAP_COLUMNS]
    assert len(df) == 2  # null lap times are kept; stg_laps filters them
    assert df.loc[0, "LapTime"] == 97_284_000_000  # nanoseconds
    assert pd.isna(df.loc[1, "LapTime"])
    assert df.loc[1, "TrackStatus"] == "12"
