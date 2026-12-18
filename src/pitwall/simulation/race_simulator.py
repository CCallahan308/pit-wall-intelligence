"""Monte Carlo race strategy simulator.

Given:
  - a list of drivers with their starting order, baseline pace, and pit cost
  - one strategy per driver (list of pit laps + compounds)
  - the degradation model fit from history
  - a Safety Car arrival rate (Poisson) per circuit

Outputs a distribution of finishing positions across N simulations.

Model, per lap and per simulation:
  1. Each car's intended lap time = base pace + tyre degradation + fuel
     load + Gaussian noise, plus pit loss on its in-lap.
  2. Track position. Cars are processed in race order (cumulative time at
     the start of the lap). A car that would finish the lap less than
     `min_follow_gap_s` behind the car ahead only passes if its intended lap
     is at least `overtake_difficulty_s` faster than that car's. Otherwise it
     is held up and finishes the lap `min_follow_gap_s` behind. This is what
     makes Monaco a procession and Monza a race.
  3. Safety Car. A Poisson number of SC periods start on uniform laps. During
     an SC period nobody passes, pit stops cost `sc_pit_loss_factor` of a
     green stop, and at the end of the period the field is bunched up to
     `sc_restart_gap_s` per car.

Earlier versions ignored track position (finishing order was pure cumulative
time) and applied the SC as `max(lap_time, 35 s)`, which never changed a real
lap time. Both made the simulator lose to a "keep the starting order"
baseline; see docs/known_limitations.md §5.

All computation is vectorised across simulations: arrays are shaped
(n_sim, n_drivers). Time unit is seconds throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pitwall.models.degradation_curve import DegradationModel

# Upper bound on n_sim * n_drivers * total_laps per run() call. Bounds memory
# and CPU of a single call (the API caps its own inputs well below this).
MAX_SIM_CELLS = 200_000_000


@dataclass
class DriverPlan:
    code: str
    grid: int  # starting order, 1 = front
    base_pace_s: float  # clean-air pace at minimum fuel
    pit_laps: list[int]
    compounds: list[str]  # one entry per stint, len(pit_laps)+1
    pit_loss_s: float = 21.0


@dataclass
class RaceConfig:
    circuit: str
    total_laps: int
    sc_rate_per_race: float = 0.6  # mean number of SC periods per race
    sc_duration_laps: int = 4  # laps per SC period
    sc_pit_loss_factor: float = 0.55  # SC stop cost as a share of a green stop
    sc_restart_gap_s: float = 0.8  # gap per car after the field bunches up
    overtake_difficulty_s: float = 0.4  # pace advantage needed to pass per lap
    min_follow_gap_s: float = 0.5  # closest a held-up car can finish a lap
    start_gap_per_slot_s: float = 0.25  # time gap per starting slot after lap 1
    fuel_burn_s_per_lap: float = 0.048  # ~0.03s/kg * 1.6kg/lap
    lap_time_noise_s: float = 0.25  # per-lap pace noise (sigma) -- traffic, kerbs, tyre temp
    pit_loss_noise_s: float = 0.8  # per-stop pit-loss variance
    sc_neutralisation_s: float = 0.0  # deprecated, ignored; kept for callers that still set it

    def __post_init__(self) -> None:
        if self.total_laps < 2:
            raise ValueError(f"total_laps must be >= 2, got {self.total_laps}")
        for name in (
            "sc_rate_per_race",
            "sc_pit_loss_factor",
            "sc_restart_gap_s",
            "overtake_difficulty_s",
            "min_follow_gap_s",
            "start_gap_per_slot_s",
            "fuel_burn_s_per_lap",
            "lap_time_noise_s",
            "pit_loss_noise_s",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if self.sc_duration_laps < 1:
            raise ValueError(f"sc_duration_laps must be >= 1, got {self.sc_duration_laps}")


@dataclass
class SimResult:
    positions: pd.DataFrame = field(default_factory=pd.DataFrame)  # rows=sim, cols=driver code
    race_times: pd.DataFrame = field(default_factory=pd.DataFrame)

    def position_distribution(self, code: str) -> pd.Series:
        return self.positions[code].value_counts().sort_index()

    def expected_finish(self, code: str) -> float:
        return float(self.positions[code].mean())


class RaceSimulator:
    def __init__(self, deg_model: DegradationModel, config: RaceConfig, seed: int = 42):
        self.deg = deg_model
        self.config = config
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Deterministic per-driver pace
    # ------------------------------------------------------------------

    def _pace_table(self, drivers: list[DriverPlan]) -> tuple[np.ndarray, np.ndarray]:
        """Noise-free lap time and pit mask, both shaped (n_drivers, total_laps).

        Column j is lap j+1. A missing degradation prediction counts as 0 s.
        """
        n_laps = self.config.total_laps
        pace = np.empty((len(drivers), n_laps))
        pit = np.zeros((len(drivers), n_laps), dtype=bool)
        laps = np.arange(1, n_laps + 1)
        fuel = self.config.fuel_burn_s_per_lap * (n_laps - laps)
        for i, d in enumerate(drivers):
            if len(d.compounds) != len(d.pit_laps) + 1:
                raise ValueError(
                    f"{d.code}: compounds ({len(d.compounds)}) must be len(pit_laps)+1 "
                    f"({len(d.pit_laps) + 1})"
                )
            deg = np.zeros(n_laps)
            stint_start = 1
            boundaries = sorted(p for p in d.pit_laps if 1 <= p < n_laps)
            for stint_idx, stint_end in enumerate([*boundaries, n_laps]):
                ages = np.arange(1, stint_end - stint_start + 2, dtype=float)
                compound = d.compounds[min(stint_idx, len(d.compounds) - 1)]
                delta = self.deg.predict_delta(compound, self.config.circuit, ages)
                deg[stint_start - 1 : stint_end] = np.nan_to_num(delta, nan=0.0)
                stint_start = stint_end + 1
            pace[i] = d.base_pace_s + deg + fuel
            for p in boundaries:
                pit[i, p - 1] = True
        return pace, pit

    def _sc_laps(self, n_sim: int) -> np.ndarray:
        """Boolean (n_sim, total_laps): True on laps run behind the Safety Car."""
        n_laps = self.config.total_laps
        sc = np.zeros((n_sim, n_laps), dtype=bool)
        if self.config.sc_rate_per_race <= 0 or n_laps < 8:
            return sc
        counts = self.rng.poisson(self.config.sc_rate_per_race, size=n_sim)
        for s in np.nonzero(counts)[0]:
            # SC periods start between lap 2 and 3 laps from the end.
            starts = self.rng.integers(2, n_laps - 2, size=counts[s])
            for start in starts:
                sc[s, start - 1 : min(n_laps, start - 1 + self.config.sc_duration_laps)] = True
        return sc

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def run(self, drivers: list[DriverPlan], n_sim: int = 10_000) -> SimResult:
        if n_sim < 1:
            raise ValueError(f"n_sim must be >= 1, got {n_sim}")
        if len(drivers) < 2:
            raise ValueError("need at least 2 drivers")
        cfg = self.config
        n_drv, n_laps = len(drivers), cfg.total_laps
        if n_sim * n_drv * n_laps > MAX_SIM_CELLS:
            raise ValueError(
                f"n_sim * drivers * laps = {n_sim * n_drv * n_laps:,} exceeds {MAX_SIM_CELLS:,}"
            )

        pace, pit = self._pace_table(drivers)
        pit_loss = np.array([d.pit_loss_s for d in drivers])
        grid = np.array([d.grid for d in drivers], dtype=float)
        sc = self._sc_laps(n_sim)
        sims = np.arange(n_sim)

        # Starting order: rank by grid (ties broken by list order).
        start_rank = np.argsort(np.argsort(grid, kind="stable"), kind="stable")
        cum = np.tile(cfg.start_gap_per_slot_s * start_rank.astype(float), (n_sim, 1))

        for lap in range(n_laps):
            lap_t = pace[:, lap][None, :] + self.rng.normal(
                0.0, cfg.lap_time_noise_s, (n_sim, n_drv)
            )
            on_sc = sc[:, lap]
            pit_now = pit[:, lap]
            if pit_now.any():
                factor = np.where(on_sc, cfg.sc_pit_loss_factor, 1.0)[:, None]
                stop = pit_loss[None, :] + self.rng.normal(
                    0.0, cfg.pit_loss_noise_s, (n_sim, n_drv)
                )
                lap_t = lap_t + np.where(pit_now[None, :], factor * stop, 0.0)

            new_cum = cum + lap_t
            # Track position: walk the field in race order at the start of the lap.
            order = np.argsort(cum, axis=1, kind="stable")
            ahead = order[:, 0]
            for k in range(1, n_drv):
                car = order[:, k]
                floor = new_cum[sims, ahead] + cfg.min_follow_gap_s
                would_pass = new_cum[sims, car] < floor
                # Under the SC nobody passes; otherwise a pass needs a clear pace edge.
                pace_edge = lap_t[sims, ahead] - lap_t[sims, car]
                passes = (pace_edge >= cfg.overtake_difficulty_s) & ~on_sc
                held = would_pass & ~passes
                new_cum[sims[held], car[held]] = floor[held]
                # The next car is constrained by whichever of the two is now behind.
                ahead = np.where(new_cum[sims, car] > new_cum[sims, ahead], car, ahead)

            # SC period ends after this lap: bunch the field up behind the leader.
            sc_ends = on_sc & (~sc[:, lap + 1] if lap + 1 < n_laps else True)
            if np.any(sc_ends):
                rows = np.nonzero(sc_ends)[0]
                o = np.argsort(new_cum[rows], axis=1, kind="stable")
                leader = new_cum[rows, o[:, 0]]
                bunched = leader[:, None] + cfg.sc_restart_gap_s * np.arange(n_drv)[None, :]
                new_cum[rows[:, None], o] = np.minimum(new_cum[rows[:, None], o], bunched)
            cum = new_cum

        finish = np.argsort(np.argsort(cum, axis=1, kind="stable"), axis=1, kind="stable") + 1
        codes = [d.code for d in drivers]
        return SimResult(
            positions=pd.DataFrame(finish, columns=codes),
            race_times=pd.DataFrame(cum, columns=codes),
        )
