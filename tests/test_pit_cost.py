"""Tests for the pit-loss model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pitwall.models.pit_cost import circuit_pit_cost, pit_loss_per_stop


def _build_race_with_stop():
    n = 30
    df = pd.DataFrame(
        {
            "Year": [2024] * n,
            "Round": [1] * n,
            "Driver": ["VER"] * n,
            "LapNumber": list(range(1, n + 1)),
            "LapTimeFuelCorrected": [80.0] * n,
            "PitInTime": [pd.NaT] * n,
            "PitOutTime": [pd.NaT] * n,
            "CircuitName": ["Monaco"] * n,
        }
    )
    # Plant a stop on lap 15 → in-lap +22s, out-lap +2s
    df.loc[14, "PitInTime"] = pd.Timestamp("2024-01-01")
    df.loc[14, "LapTimeFuelCorrected"] = 102.0
    df.loc[15, "LapTimeFuelCorrected"] = 82.0
    return df


def test_pit_loss_recovers_planted_value():
    df = _build_race_with_stop()
    stops = pit_loss_per_stop(df)
    assert len(stops) == 1
    # planted: (102 + 82) - 2*80 = 24s
    assert abs(stops["PitLossS"].iloc[0] - 24.0) < 0.5


def test_circuit_pit_cost_returns_ci():
    # Plant noisy stops across drivers so the bootstrap CI has real width
    rng = np.random.default_rng(0)
    races = []
    for drv in ["VER", "HAM", "LEC", "NOR", "RUS", "SAI", "PER", "ALO", "PIA", "TSU"]:
        df = _build_race_with_stop()
        df["Driver"] = drv
        # add per-driver noise to the in-lap and out-lap
        df.loc[14, "LapTimeFuelCorrected"] = 102.0 + rng.normal(0, 0.6)
        df.loc[15, "LapTimeFuelCorrected"] = 82.0 + rng.normal(0, 0.4)
        races.append(df)
    big = pd.concat(races, ignore_index=True)
    stops = pit_loss_per_stop(big)
    cost = circuit_pit_cost(stops, n_bootstrap=500)
    assert len(cost) == 1
    assert cost["CI95LowS"].iloc[0] <= cost["MedianPitLossS"].iloc[0] <= cost["CI95HighS"].iloc[0]
    assert cost["CI95HighS"].iloc[0] > cost["CI95LowS"].iloc[0]  # CI has non-zero width


def _synthetic_stops(circuits: dict[str, tuple[float, float]], n: int = 40) -> pd.DataFrame:
    """Skewed pit losses (a few slow stops) so mean != median per circuit."""
    rows = []
    for i, (circuit, (loc, scale)) in enumerate(circuits.items()):
        rng = np.random.default_rng(100 + i)
        base = loc + rng.normal(0, scale, size=n)
        slow = rng.random(n) < 0.15
        base[slow] += rng.uniform(5, 15, size=slow.sum())
        rows.extend({"CircuitName": circuit, "PitLossS": float(v)} for v in base)
    return pd.DataFrame(rows)


def test_median_lies_inside_its_own_ci_on_skewed_data():
    """Regression: the CI used to bootstrap the *mean*, so the reported median
    could fall outside its own 'median CI' when the data are right-skewed."""
    stops = _synthetic_stops({"A": (22.0, 0.8), "B": (25.0, 1.0), "C": (20.0, 0.5)})
    cost = circuit_pit_cost(stops, n_bootstrap=1000)
    assert len(cost) == 3
    for r in cost.itertuples():
        assert r.CI95LowS <= r.MedianPitLossS <= r.CI95HighS, r.CircuitName
        assert r.CI95HighS > r.CI95LowS


def test_ci_is_for_the_median_not_the_mean():
    stops = _synthetic_stops({"A": (22.0, 0.8)}, n=200)
    r = circuit_pit_cost(stops, n_bootstrap=1000).iloc[0]
    # Right-skewed data: mean is well above the median, and above the median CI.
    assert r.MeanPitLossS > r.MedianPitLossS + 0.5
    assert r.MeanPitLossS > r.CI95HighS


def test_cis_stable_when_unrelated_circuit_is_added():
    base = _synthetic_stops({"A": (22.0, 0.8), "C": (20.0, 0.5)})
    more = _synthetic_stops({"A": (22.0, 0.8), "B": (25.0, 1.0), "C": (20.0, 0.5)})
    # Same data for A and C in both frames (per-circuit generators are seeded by index,
    # so rebuild A and C explicitly to keep their rows identical).
    more = pd.concat(
        [base[base["CircuitName"].isin(["A", "C"])], more[more["CircuitName"] == "B"]],
        ignore_index=True,
    )
    c0 = circuit_pit_cost(base, n_bootstrap=500).set_index("CircuitName")
    c1 = circuit_pit_cost(more, n_bootstrap=500).set_index("CircuitName")
    cols = ["MedianPitLossS", "CI95LowS", "CI95HighS"]
    pd.testing.assert_frame_equal(c0.loc[["A", "C"], cols], c1.loc[["A", "C"], cols])


def test_ci_reproducible_for_fixed_seed_and_differs_across_seeds():
    stops = _synthetic_stops({"A": (22.0, 0.8)})
    a1 = circuit_pit_cost(stops, n_bootstrap=300, seed=1)
    a2 = circuit_pit_cost(stops, n_bootstrap=300, seed=1)
    b = circuit_pit_cost(stops, n_bootstrap=300, seed=2)
    pd.testing.assert_frame_equal(a1, a2)
    assert a1["CI95LowS"].iloc[0] != b["CI95LowS"].iloc[0]
