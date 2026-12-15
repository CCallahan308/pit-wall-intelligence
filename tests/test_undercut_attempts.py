"""Tests for the rival-based undercut attempt builder, on tiny hand-built races."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pitwall.analysis.undercut_attempts import (
    build_attempts,
    build_label_audit,
    prepare_laps,
)


def _race(n_laps: int, spec: dict[str, dict]) -> pd.DataFrame:
    """spec[driver] = {base, pos, pit_laps, bad_laps, status}; lap time = base (+25 on pit laps)."""
    rows = []
    for drv, s in spec.items():
        for lap in range(1, n_laps + 1):
            t = s["base"] + (25.0 if lap in s.get("pit_laps", []) else 0.0)
            rows.append(
                {
                    "Year": 2023,
                    "Round": 1,
                    "Driver": drv,
                    "LapNumber": float(lap),
                    "LapTime": pd.to_timedelta(t, unit="s"),
                    "Position": float(s["pos"](lap)),
                    "Compound": "MEDIUM",
                    "TyreLife": float(lap),
                    "PitInTime": pd.Timestamp("2023-01-01")
                    if lap in s.get("pit_laps", [])
                    else pd.NaT,
                    "TrackStatus": s.get("status", {}).get(lap, "1"),
                }
            )
    df = pd.DataFrame(rows)
    df["Source"] = "openf1"
    return df


def test_undercut_that_works() -> None:
    # A is 1 s behind R. A stops lap 10, R answers lap 12. A's fresh tyres are 5 s/lap faster.
    spec = {
        "R": {"base": 90.0, "pos": lambda lap: 1, "pit_laps": [12]},
        "A": {"base": 91.0, "pos": lambda lap: 2, "pit_laps": [10]},
    }
    df = _race(20, spec)
    df.loc[(df.Driver == "A") & (df.LapNumber > 10), "LapTime"] -= pd.to_timedelta(5.0, unit="s")
    att, _ = build_attempts(prepare_laps(df))
    a = att[att.attacker == "A"]
    assert len(a) == 1
    row = a.iloc[0]
    assert row.rival == "R" and bool(row.resolved) and row.response_lag == 2
    assert row.gap0_s == pytest.approx(9.0 * 1.0)  # 1 s/lap slower for 9 laps
    assert row.success == 1


def test_rival_that_already_stopped_is_excluded() -> None:
    spec = {
        "R": {"base": 90.0, "pos": lambda lap: 1, "pit_laps": [10]},
        "A": {"base": 91.0, "pos": lambda lap: 2, "pit_laps": [10]},
    }
    att, ex = build_attempts(prepare_laps(_race(20, spec)))
    assert att[att.attacker == "A"].empty
    assert ex["rival_stopped_first"] >= 1


def test_safety_car_inside_window_is_excluded() -> None:
    spec = {
        "R": {"base": 90.0, "pos": lambda lap: 1, "pit_laps": [12], "status": {11: "14"}},
        "A": {"base": 91.0, "pos": lambda lap: 2, "pit_laps": [10]},
    }
    att, ex = build_attempts(prepare_laps(_race(20, spec)))
    assert att[att.attacker == "A"].empty
    assert ex["neutralised"] == 1


def test_rival_that_never_answers_is_unresolved_not_a_failure() -> None:
    spec = {
        "R": {"base": 90.0, "pos": lambda lap: 1},
        "A": {"base": 91.0, "pos": lambda lap: 2, "pit_laps": [5]},
    }
    att, _ = build_attempts(prepare_laps(_race(20, spec)))
    row = att.iloc[0]
    assert not bool(row.resolved) and np.isnan(row.success)


def test_clock_goes_nan_after_an_untimed_lap() -> None:
    df = _race(10, {"A": {"base": 90.0, "pos": lambda lap: 1}})
    df.loc[df.LapNumber == 4, "LapTime"] = pd.NaT
    out = prepare_laps(df)
    assert out.loc[out.LapNumber == 3, "clock_s"].iloc[0] == pytest.approx(270.0)
    assert out.loc[out.LapNumber >= 4, "clock_s"].isna().all()


def test_label_audit_flags_gain_caused_by_car_ahead_stopping() -> None:
    # A stops lap 8 from P2 and drops to P3; the car ahead (R) stops lap 11 so A ends P1... then label=1
    pos_a = lambda lap: 2 if lap < 8 else (3 if lap < 12 else 1)  # noqa: E731
    spec = {
        "R": {"base": 90.0, "pos": lambda lap: 1 if lap < 12 else 2, "pit_laps": [11]},
        "A": {"base": 90.5, "pos": pos_a, "pit_laps": [8]},
        "C": {"base": 91.0, "pos": lambda lap: 3 if lap < 8 else 2 if lap < 12 else 3},
    }
    audit = build_label_audit(prepare_laps(_race(30, spec)))
    a = audit[audit.driver == "A"].iloc[0]
    assert a.label == 1 and a.n_ahead_stop_next4 >= 1


def test_load_requires_files(tmp_path) -> None:
    from pitwall.analysis.undercut_attempts import load_race_laps

    with pytest.raises(FileNotFoundError):
        load_race_laps(tmp_path)


def test_pace_difference_is_attacker_minus_rival_on_clean_laps() -> None:
    spec = {
        "R": {"base": 90.0, "pos": lambda lap: 1, "pit_laps": [12]},
        "A": {"base": 91.0, "pos": lambda lap: 2, "pit_laps": [10]},
    }
    att, _ = build_attempts(prepare_laps(_race(20, spec)))
    assert att.iloc[0].pace_diff_s == pytest.approx(1.0)
