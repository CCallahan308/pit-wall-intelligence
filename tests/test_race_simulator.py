"""Unit tests for the Monte Carlo race simulator (no warehouse needed)."""

from __future__ import annotations

import numpy as np
import pytest

from pitwall.models.degradation_curve import DegradationModel
from pitwall.simulation.race_simulator import DriverPlan, RaceConfig, RaceSimulator


def _flat_deg() -> DegradationModel:
    """A degradation model with no curves: predict_delta returns NaN -> 0 s."""
    return DegradationModel()


def _plan(code: str, grid: int, pace: float, pits: list[int] | None = None) -> DriverPlan:
    pits = pits or []
    return DriverPlan(
        code=code,
        grid=grid,
        base_pace_s=pace,
        pit_laps=pits,
        compounds=["MEDIUM"] * (len(pits) + 1),
        pit_loss_s=22.0,
    )


def _config(**kw) -> RaceConfig:
    base = {"circuit": "Test GP", "total_laps": 30, "sc_rate_per_race": 0.0}
    base.update(kw)
    return RaceConfig(**base)


def test_faster_car_passes_when_overtaking_is_easy():
    drivers = [_plan("SLO", 1, 80.0), _plan("FST", 2, 79.0)]
    sim = RaceSimulator(_flat_deg(), _config(overtake_difficulty_s=0.3), seed=1)
    res = sim.run(drivers, n_sim=200)
    assert res.expected_finish("FST") < 1.1


def test_faster_car_is_held_up_when_overtaking_is_hard():
    """Monaco case: a 1 s/lap faster car cannot pass with a 2 s threshold."""
    drivers = [_plan("SLO", 1, 80.0), _plan("FST", 2, 79.0)]
    sim = RaceSimulator(_flat_deg(), _config(overtake_difficulty_s=2.0), seed=1)
    res = sim.run(drivers, n_sim=200)
    # Lap-time noise lets an occasional pass through over 30 laps.
    assert res.expected_finish("SLO") < 1.2
    # Held up: finishes just behind, never more than a few gaps back.
    gap = (res.race_times["FST"] - res.race_times["SLO"]).median()
    assert 0 < gap < 2.0


def test_pit_stop_costs_position_on_equal_pace():
    drivers = [_plan("PIT", 1, 80.0, pits=[10]), _plan("STY", 2, 80.0)]
    sim = RaceSimulator(_flat_deg(), _config(), seed=2)
    res = sim.run(drivers, n_sim=200)
    assert res.expected_finish("STY") < 1.05


def test_safety_car_bunches_the_field():
    drivers = [_plan("A", 1, 78.0), _plan("B", 2, 80.0)]
    no_sc = RaceSimulator(_flat_deg(), _config(sc_rate_per_race=0.0), seed=3).run(drivers, 300)
    with_sc = RaceSimulator(_flat_deg(), _config(sc_rate_per_race=3.0), seed=3).run(drivers, 300)
    gap_no_sc = (no_sc.race_times["B"] - no_sc.race_times["A"]).mean()
    gap_sc = (with_sc.race_times["B"] - with_sc.race_times["A"]).mean()
    assert gap_sc < gap_no_sc - 5.0


def test_safety_car_makes_stops_cheaper():
    drivers = [_plan("PIT", 1, 80.0, pits=[15]), _plan("STY", 2, 80.0)]
    cfg = _config(sc_rate_per_race=0.0, sc_pit_loss_factor=0.5)
    sim = RaceSimulator(_flat_deg(), cfg, seed=4)
    sc = np.zeros((1, cfg.total_laps), dtype=bool)
    sc[0, 14] = True
    sim._sc_laps = lambda n_sim: np.repeat(sc, n_sim, axis=0)  # type: ignore[method-assign]
    res = sim.run(drivers, n_sim=50)
    lost = (res.race_times["PIT"] - res.race_times["STY"]).median()
    # Without the SC the stop would cost ~22 s; the restart bunching then
    # caps the deficit at a restart gap.
    assert lost < 5.0


def test_positions_are_a_permutation():
    drivers = [_plan(c, i + 1, 80.0 + 0.1 * i, pits=[12]) for i, c in enumerate("ABCDEF")]
    res = RaceSimulator(_flat_deg(), _config(sc_rate_per_race=1.0), seed=5).run(drivers, 100)
    rows = np.sort(res.positions.to_numpy(), axis=1)
    assert (rows == np.arange(1, 7)).all()


def test_same_seed_is_deterministic():
    drivers = [_plan("A", 1, 80.0, pits=[10]), _plan("B", 2, 79.8, pits=[12])]
    a = RaceSimulator(_flat_deg(), _config(sc_rate_per_race=1.0), seed=9).run(drivers, 50)
    b = RaceSimulator(_flat_deg(), _config(sc_rate_per_race=1.0), seed=9).run(drivers, 50)
    assert a.positions.equals(b.positions)


@pytest.mark.parametrize(
    "kw",
    [
        {"total_laps": 1},
        {"overtake_difficulty_s": -0.1},
        {"lap_time_noise_s": float("nan")},
        {"sc_duration_laps": 0},
    ],
)
def test_config_rejects_invalid_values(kw):
    with pytest.raises(ValueError):
        _config(**kw)


def test_run_rejects_mismatched_compounds_and_bad_sizes():
    bad = DriverPlan("X", 1, 80.0, pit_laps=[5], compounds=["SOFT"])
    ok = _plan("Y", 2, 80.0)
    sim = RaceSimulator(_flat_deg(), _config(), seed=0)
    with pytest.raises(ValueError):
        sim.run([bad, ok], n_sim=10)
    with pytest.raises(ValueError):
        sim.run([ok], n_sim=10)
    with pytest.raises(ValueError):
        sim.run([ok, _plan("Z", 3, 80.0)], n_sim=0)
