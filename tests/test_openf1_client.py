"""Unit tests for the OpenF1 -> FastF1-schema mapping.

Fixtures under tests/fixtures/openf1/ are small slices of real OpenF1
responses: Verstappen's laps and stints from the 2023 Bahrain GP, and
race-control messages from Bahrain (sector yellows, a VSC, deleted lap
times) and Australia 2023 (safety cars and three red flags).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pitwall.ingest.openf1_client import (
    RAW_LAP_COLUMNS,
    OpenF1Error,
    RaceSession,
    assign_stints,
    build_laps_frame,
    build_schedule,
    deleted_laps,
    pit_times,
    position_at,
    status_for_interval,
    track_status_changes,
    tyre_life,
    validate_records,
)

FIX = Path(__file__).parent / "fixtures" / "openf1"
BAHRAIN = RaceSession(2023, 1, "Bahrain Grand Prix", 7953, pd.Timestamp("2023-03-05T15:00:00Z"))


def load(name: str):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture
def ver_laps() -> pd.DataFrame:
    df = pd.DataFrame(load("bahrain_2023_ver_laps.json"))
    return df.sort_values("lap_number").reset_index(drop=True)


# -- TyreLife ---------------------------------------------------------------


def test_tyre_life_matches_fastf1_convention():
    # FastF1 2021 Bahrain: a used medium (age 3) reads TyreLife 4 on lap 1,
    # and a fresh tyre reads 1 on its out-lap.
    assert tyre_life(3, lap_start=1, lap_number=1) == 4.0
    assert tyre_life(0, lap_start=15, lap_number=15) == 1.0
    assert tyre_life(0, lap_start=15, lap_number=16) == 2.0
    assert tyre_life(None, lap_start=1, lap_number=5) == 5.0


def test_assign_stints_sets_compound_tyre_life_and_in_laps(ver_laps):
    out = assign_stints(ver_laps, load("bahrain_2023_ver_stints.json")).set_index("lap_number")
    assert out.loc[1, "Stint"] == 1.0
    assert out.loc[1, "Compound"] == "SOFT"
    assert out.loc[1, "TyreLife"] == 4.0  # stint 1 started on 3-lap-old softs
    assert out.loc[14, "TyreLife"] == 17.0
    assert out.loc[15, "Stint"] == 2.0
    assert out.loc[15, "TyreLife"] == 1.0
    # In-lap = last lap of a stint that has a successor.
    assert bool(out.loc[14, "is_in_lap"])
    assert not out[out.index != 14]["is_in_lap"].any()


# -- Pit in / out -----------------------------------------------------------


def test_pit_in_on_in_lap_and_pit_out_on_flagged_out_lap(ver_laps):
    laps = assign_stints(ver_laps, load("bahrain_2023_ver_stints.json"))
    out = pit_times(laps, BAHRAIN.session_start).set_index("lap_number")
    assert out["PitInTime"].notna().tolist() == [False, False, False, True, False, False]
    assert out["PitOutTime"].notna().tolist() == [False, False, False, False, True, False]
    # In-lap 14 started 15:24:56.258 and took 101.295 s -> ends 26:37.553 after 15:00.
    assert out.loc[14, "PitInTime"] == pd.Timedelta(minutes=26, seconds=37.553)
    assert out.loc[15, "PitOutTime"] == pd.Timedelta(minutes=26, seconds=37.537)


# -- TrackStatus ------------------------------------------------------------


def test_vsc_sequence_bahrain():
    changes = track_status_changes(load("bahrain_2023_race_control.json"))
    codes = [c for _, c in changes]
    # Sector-16 yellow, then VSC deployed, VSC ending, then track clear.
    assert codes[-4:] == ["2", "6", "7", "1"]


def test_same_second_yellow_and_clear_is_not_a_change():
    rc = [
        {
            "date": "2023-03-05T15:04:09+00:00",
            "category": "Flag",
            "flag": "YELLOW",
            "scope": "Sector",
            "sector": 4,
            "message": "YELLOW IN TRACK SECTOR 4",
        },
        {
            "date": "2023-03-05T15:04:09+00:00",
            "category": "Flag",
            "flag": "CLEAR",
            "scope": "Sector",
            "sector": 4,
            "message": "CLEAR IN TRACK SECTOR 4",
        },
    ]
    assert track_status_changes(rc) == []


def test_safety_car_and_red_flags_australia():
    changes = track_status_changes(load("australia_2023_race_control.json"))
    seq = [c for _, c in changes]
    # Pit-exit green does not count; SC lap 1, SC + red on lap 8, VSC lap 18,
    # SC + red at lap 54-55, red at lap 57, red after the chequered flag.
    assert seq == ["4", "1", "4", "5", "1", "6", "7", "1", "4", "5", "1", "5", "1", "5"]


def test_status_for_interval_concatenates_in_time_order():
    t = pd.Timestamp
    changes = [
        (t("2023-01-01T00:01:00Z"), "6"),
        (t("2023-01-01T00:02:00Z"), "7"),
        (t("2023-01-01T00:02:10Z"), "1"),
    ]
    lap = (t("2023-01-01T00:00:30Z"), t("2023-01-01T00:02:20Z"))
    assert status_for_interval(changes, *lap) == "1671"
    assert status_for_interval(changes, t("2023-01-01T00:01:10Z"), t("2023-01-01T00:01:50Z")) == "6"
    assert status_for_interval([], *lap) == "1"


# -- Position and deleted laps ----------------------------------------------


def test_position_at_lap_end_uses_last_value_before():
    pos = load("bahrain_2023_position.json")
    assert position_at(pos, 1, pd.Timestamp("2023-03-05T15:05:17Z")) == 1.0
    assert position_at(pos, 1, pd.Timestamp("2023-03-05T15:30:00Z")) == 2.0  # after the stop
    assert position_at(pos, 1, pd.Timestamp("2023-03-05T15:40:00Z")) == 1.0
    assert pd.isna(position_at(pos, 1, pd.Timestamp("2023-03-05T13:00:00Z")))


def test_deleted_laps_parse_driver_and_lap():
    gone = deleted_laps(load("bahrain_2023_race_control.json"))
    assert {(4, 3), (77, 7), (16, 8)} <= gone


# -- Schedule, validation, frame --------------------------------------------


def test_schedule_skips_testing_and_cancelled_meetings():
    meetings = [
        {"meeting_key": 1, "meeting_name": "Pre-Season Testing", "date_start": "2023-02-23"},
        {"meeting_key": 2, "meeting_name": "Bahrain Grand Prix", "date_start": "2023-03-03"},
        {
            "meeting_key": 3,
            "meeting_name": "Emilia Romagna Grand Prix",
            "date_start": "2023-05-19",
            "is_cancelled": True,
        },
        {"meeting_key": 4, "meeting_name": "Monaco Grand Prix", "date_start": "2023-05-26"},
    ]
    sessions = [
        {
            "session_key": 10,
            "meeting_key": 2,
            "session_name": "Race",
            "date_start": "2023-03-05T15:00Z",
        },
        {
            "session_key": 11,
            "meeting_key": 4,
            "session_name": "Sprint",
            "date_start": "2023-05-27T15:00Z",
        },
        {
            "session_key": 12,
            "meeting_key": 4,
            "session_name": "Race",
            "date_start": "2023-05-28T13:00Z",
        },
    ]
    sched = build_schedule(2023, meetings, sessions)
    assert [(r.round, r.meeting_name, r.session_key) for r in sched] == [
        (1, "Bahrain Grand Prix", 10),
        (2, "Monaco Grand Prix", 12),
    ]


def test_validate_records_rejects_missing_keys():
    with pytest.raises(OpenF1Error):
        validate_records("stints", [{"driver_number": 1}])
    with pytest.raises(OpenF1Error):
        validate_records("laps", {"detail": "oops"})


def test_build_laps_frame_schema():
    df = build_laps_frame(
        BAHRAIN,
        load("bahrain_2023_drivers.json"),
        load("bahrain_2023_ver_laps.json"),
        load("bahrain_2023_ver_stints.json"),
        load("bahrain_2023_position.json"),
        load("bahrain_2023_race_control.json"),
    )
    assert tuple(df.columns) == RAW_LAP_COLUMNS
    assert len(df) == 6
    assert df["Driver"].unique().tolist() == ["VER"]
    assert str(df["LapTime"].dtype) == "timedelta64[ns]"
    assert str(df["PitInTime"].dtype) == "timedelta64[ns]"
    assert df["Year"].dtype == "int64"
    assert df["SessionType"].eq("R").all()
    assert df.loc[df["LapNumber"] == 1, "LapTime"].iloc[0] == pd.Timedelta(seconds=99.359)


def test_red_flag_lap_is_left_untimed():
    laps = load("bahrain_2023_ver_laps.json")
    laps[0] = {**laps[0], "lap_duration": 2014.7}  # a lap spanning a red-flag stoppage
    df = build_laps_frame(BAHRAIN, load("bahrain_2023_drivers.json"), laps, [], [], [])
    assert pd.isna(df.loc[df["LapNumber"] == 1, "LapTime"].iloc[0])
    assert df["LapTime"].notna().sum() == 5


def test_raw_columns_match_snowflake_loader():
    import importlib.util
    import sys

    path = Path(__file__).parents[1] / "scripts" / "load_snowflake.py"
    spec = importlib.util.spec_from_file_location("load_snowflake", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["load_snowflake"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    assert tuple(c for c, _, _ in mod.RAW_LAP_COLUMNS) == RAW_LAP_COLUMNS
