"""Tests for the SC/VSC/GREEN pit-type classification in fact_pit_stop.

These run against the actual DuckDB warehouse and skip if it isn't built.
That's the right scope -- the classification logic is pure SQL and the
warehouse is the canonical place to validate it.
"""

from __future__ import annotations

import pytest

from pitwall.config import DUCKDB_PATH


@pytest.fixture
def warehouse():
    if not DUCKDB_PATH.exists():
        pytest.skip("DuckDB warehouse not built; skipping integration tests")
    import duckdb

    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    yield con
    con.close()


def test_pit_type_values_are_in_known_set(warehouse):
    types = set(warehouse.execute("select distinct pit_type from fact_pit_stop").df()["pit_type"])
    assert types.issubset({"GREEN", "SC", "VSC", "YELLOW", "RED"})
    # There must be at least some GREEN stops or the warehouse is broken
    assert "GREEN" in types


def test_green_dominates(warehouse):
    """In modern F1, green-flag stops outnumber SC/VSC by ~10:1."""
    counts = warehouse.execute("select pit_type, count(*) as n from fact_pit_stop group by 1").df()
    counts_dict = dict(zip(counts["pit_type"], counts["n"], strict=False))
    green = counts_dict.get("GREEN", 0)
    other = sum(v for k, v in counts_dict.items() if k != "GREEN")
    assert green > other, f"GREEN ({green}) should outnumber all others ({other})"


def test_sc_stops_are_cheaper_than_green_on_the_field_measure(warehouse):
    """The point of the SC/VSC distinction: measured against the field on the
    same laps, a Safety Car stop costs less than a green-flag stop. The
    green-baseline pit_loss_s cannot show this (SC laps are slow for everyone)."""
    df = warehouse.execute(
        "select pit_type, median(field_pit_loss_s) as med, min(field_pit_loss_s) as lo "
        "from fact_pit_stop where pit_type in ('GREEN', 'SC') group by 1"
    ).df()
    med = dict(zip(df["pit_type"], df["med"], strict=True))
    if "SC" not in med:
        pytest.skip("No SC stops in current warehouse")
    assert med["SC"] < med["GREEN"], med
    assert df.loc[df["pit_type"] == "SC", "lo"].iloc[0] < 10.0


def test_non_green_stops_have_field_loss_in_bounds(warehouse):
    bad = (
        warehouse.execute(
            "select count(*) as n from fact_pit_stop where pit_type != 'GREEN' "
            "and (field_pit_loss_s is null or field_pit_loss_s not between -10 and 60)"
        )
        .df()["n"]
        .iloc[0]
    )
    assert bad == 0


def test_green_stops_in_realistic_range(warehouse):
    """GREEN stops must fall in [5, 45] seconds. Anything else means the
    SC/VSC filter let through a non-green stop."""
    bad = (
        warehouse.execute(
            "select count(*) as n from fact_pit_stop "
            "where pit_type = 'GREEN' and (pit_loss_s < 5 or pit_loss_s > 45)"
        )
        .df()["n"]
        .iloc[0]
    )
    assert bad == 0, f"{bad} GREEN stops fall outside [5, 45] s"
