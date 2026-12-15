"""Rival-based undercut attempts, and an audit of the "position after 5 laps" label.

Two things live here, both computed from the raw lap parquet files only:

1. ``build_label_audit`` re-creates the repo's original undercut label (position
   five laps after a green-flag stop is better than position on the in-lap) and
   tags every stop with the events that can flip it without any tactical skill:
   a car ahead stopping, a car ahead retiring, or a neutralisation late in the
   window.
2. ``build_attempts`` defines an undercut attempt against one named rival and
   scores it when that rival has answered, so the outcome is a head-to-head
   result between two cars and not a change in classified position.

Definitions (attacker A stops on lap L, rival R is the car one place ahead on
lap L-1):

* R must not stop on lap L-1 or L, so A's stop is the first of the pair.
* No safety car, VSC or red flag (FastF1 codes 4-7 in TrackStatus) on either car
  from lap L-2 to lap L+``max_response``+1, whether or not the rival answers.
* The attempt resolves when R stops on lap L+1..L+``MAX_RESPONSE_LAPS``. It is
  scored at the end of R's out-lap (lap r+1).
* ``success`` is 1 when A's race clock at that lap is smaller than R's, so A is
  ahead of R on the road.
* ``gap0_s`` is A's race clock minus R's at the end of lap L-1, in seconds.

Race clock: FastF1 sessions carry ``Time`` (session time at lap end). OpenF1
files have no ``Time``, so the clock is the running sum of ``LapTime``. The
running sum becomes NaN after the first untimed lap, and attempts that touch a
NaN clock are dropped and counted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MAX_RESPONSE_LAPS = 6
NEUTRALISED_CODES = "4567"
KEY = ["Year", "Round"]

# Columns that must exist in every race parquet (FastF1 and OpenF1 files both have them).
_REQUIRED = [
    "Year",
    "Round",
    "Driver",
    "LapNumber",
    "LapTime",
    "Position",
    "Compound",
    "TyreLife",
    "PitInTime",
    "TrackStatus",
]
ATTEMPT_COLUMNS = [
    "Year",
    "Round",
    "source",
    "attacker",
    "rival",
    "stop_lap",
    "gap0_s",
    "attacker_tyre_age",
    "rival_tyre_age",
    "compound_before",
    "compound_after",
    "race_progress",
    "pace_diff_s",
    "resolved",
    "success",
    "gain_s",
    "response_lag",
]
_COMPOUND_RANK = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}


def load_race_laps(raw_dir: Path) -> pd.DataFrame:
    """Read every ``laps/year=*/round=*/session=R.parquet`` under ``raw_dir``.

    Raises ``FileNotFoundError`` when no files exist and ``ValueError`` when a
    file lacks a required column, so a broken ingest fails loudly.
    """
    files = sorted(Path(raw_dir).glob("laps/year=*/round=*/session=R.parquet"))
    if not files:
        raise FileNotFoundError(f"no race lap parquet files under {raw_dir}/laps")
    frames = []
    for f in files:
        df = pd.read_parquet(f)
        missing = [c for c in _REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"{f} is missing columns {missing}")
        df["Source"] = "fastf1" if "Time" in df.columns else "openf1"
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def prepare_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Add ``clock_s`` (race clock at lap end), ``ts`` (track status text) and ``source``."""
    df = laps.copy()
    df["LapNumber"] = df["LapNumber"].astype(int)
    df = df.sort_values([*KEY, "Driver", "LapNumber"]).reset_index(drop=True)
    lap_s = df["LapTime"].dt.total_seconds()
    # skipna=False: a NaN lap time poisons every later lap, so a clock is never
    # silently short by the length of an untimed lap.
    cum = lap_s.groupby([df["Year"], df["Round"], df["Driver"]]).cumsum(skipna=False)
    if "Time" in df.columns:
        df["clock_s"] = df["Time"].dt.total_seconds().where(df["Time"].notna(), cum)
    else:
        df["clock_s"] = cum
    df["ts"] = df["TrackStatus"].astype(str).fillna("")
    df["pit_in"] = df["PitInTime"].notna()
    df["lap_s"] = lap_s
    return df


@dataclass
class _DriverRace:
    """Per-driver arrays indexed by lap number (index 0 unused)."""

    pos: np.ndarray
    clock: np.ndarray
    pit_in: np.ndarray
    lap_s: np.ndarray
    ts: list[str]
    tyre: np.ndarray
    compound: list[str]
    last_lap: int


class RaceIndex:
    """Fast per-(race, driver, lap) lookups over a prepared lap frame."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.drivers: dict[tuple[int, int, str], _DriverRace] = {}
        self.by_race: dict[tuple[int, int], list[str]] = {}
        self.max_lap: dict[tuple[int, int], int] = {}
        for (year, rnd), race in df.groupby(KEY, sort=True):
            n = int(race["LapNumber"].max()) + 2
            self.max_lap[(int(year), int(rnd))] = n - 2
            names = []
            for drv, g in race.groupby("Driver"):
                laps = g["LapNumber"].to_numpy()
                dr = _DriverRace(
                    pos=np.full(n, np.nan),
                    clock=np.full(n, np.nan),
                    pit_in=np.zeros(n, dtype=bool),
                    lap_s=np.full(n, np.nan),
                    ts=[""] * n,
                    tyre=np.full(n, np.nan),
                    compound=[""] * n,
                    last_lap=int(laps.max()),
                )
                dr.pos[laps] = g["Position"].to_numpy(dtype=float)
                dr.clock[laps] = g["clock_s"].to_numpy(dtype=float)
                dr.pit_in[laps] = g["pit_in"].to_numpy()
                dr.lap_s[laps] = g["lap_s"].to_numpy(dtype=float)
                dr.tyre[laps] = g["TyreLife"].to_numpy(dtype=float)
                for lap, ts, comp in zip(laps, g["ts"], g["Compound"].astype(str), strict=True):
                    dr.ts[lap] = ts
                    dr.compound[lap] = comp
                self.drivers[(int(year), int(rnd), str(drv))] = dr
                names.append(str(drv))
            self.by_race[(int(year), int(rnd))] = names

    def get(self, year: int, rnd: int, drv: str) -> _DriverRace:
        return self.drivers[(year, rnd, drv)]

    def driver_at_position(self, year: int, rnd: int, lap: int, position: int) -> str | None:
        for d in self.by_race[(year, rnd)]:
            dr = self.drivers[(year, rnd, d)]
            if lap < len(dr.pos) and dr.pos[lap] == position:
                return d
        return None


def _neutralised(dr: _DriverRace, first: int, last: int) -> bool:
    for lap in range(max(first, 1), min(last, len(dr.ts) - 1) + 1):
        if any(c in dr.ts[lap] for c in NEUTRALISED_CODES):
            return True
    return False


def pace_difference(
    a: _DriverRace, r: _DriverRace, lap: int, window: int = 5, min_laps: int = 3
) -> float:
    """Median of (A - R) lap time over the ``window`` laps before ``lap``, clean laps only.

    A lap counts when both cars ran it under green (TrackStatus exactly "1"), neither
    was on an in-lap or out-lap, and both have a time. NaN if fewer than ``min_laps`` qualify.
    """
    diffs = []
    for j in range(max(lap - window, 2), lap):
        if a.ts[j] != "1" or r.ts[j] != "1":
            continue
        if a.pit_in[j] or r.pit_in[j] or a.pit_in[j - 1] or r.pit_in[j - 1]:
            continue
        d = a.lap_s[j] - r.lap_s[j]
        if not np.isnan(d):
            diffs.append(d)
    return float(np.median(diffs)) if len(diffs) >= min_laps else float("nan")


def _stop_laps(dr: _DriverRace) -> list[int]:
    return [int(i) for i in np.flatnonzero(dr.pit_in)]


def build_attempts(
    df: pd.DataFrame, max_response: int = MAX_RESPONSE_LAPS
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return (attempts, exclusion counts) for every stop that has a rival ahead.

    ``attempts`` has one row per attempt. ``resolved`` is False when the rival
    did not stop within ``max_response`` laps, and those rows carry no
    ``success``.
    """
    idx = RaceIndex(df)
    source_of = df.groupby("Year")["Source"].first().to_dict()
    rows: list[dict] = []
    ex = {
        "stops": 0,
        "no_rival_ahead": 0,
        "rival_stopped_first": 0,
        "neutralised": 0,
        "no_valid_clock": 0,
        "behind_on_road_mismatch": 0,
        "unresolved_rival_never_stopped": 0,
    }
    for (year, rnd), names in idx.by_race.items():
        max_lap = idx.max_lap[(year, rnd)]
        for drv in names:
            a = idx.get(year, rnd, drv)
            for lap in _stop_laps(a):
                ex["stops"] += 1
                if lap < 2 or lap + 1 > max_lap:
                    ex["no_rival_ahead"] += 1
                    continue
                p_prev = a.pos[lap - 1]
                if np.isnan(p_prev) or p_prev <= 1:
                    ex["no_rival_ahead"] += 1
                    continue
                rival = idx.driver_at_position(year, rnd, lap - 1, int(p_prev) - 1)
                if rival is None:
                    ex["no_rival_ahead"] += 1
                    continue
                r = idx.get(year, rnd, rival)
                if r.pit_in[lap - 1] or r.pit_in[lap]:
                    ex["rival_stopped_first"] += 1
                    continue
                resp = [
                    j
                    for j in range(1, max_response + 1)
                    if lap + j <= max_lap and r.pit_in[lap + j]
                ]
                # Same window for every attempt, answered or not, so that whether an
                # attempt is kept never depends on what the rival does later.
                end = min(lap + max_response + 1, max_lap)
                if _neutralised(a, lap - 2, end) or _neutralised(r, lap - 2, end):
                    ex["neutralised"] += 1
                    continue
                gap0 = a.clock[lap - 1] - r.clock[lap - 1]
                if np.isnan(gap0):
                    ex["no_valid_clock"] += 1
                    continue
                if gap0 <= 0:
                    ex["behind_on_road_mismatch"] += 1
                    continue
                base = {
                    "Year": year,
                    "Round": rnd,
                    "source": source_of[year],
                    "attacker": drv,
                    "rival": rival,
                    "stop_lap": lap,
                    "gap0_s": float(gap0),
                    "attacker_tyre_age": float(a.tyre[lap]),
                    "rival_tyre_age": float(r.tyre[lap]),
                    "compound_before": _COMPOUND_RANK.get(a.compound[lap], np.nan),
                    "compound_after": _COMPOUND_RANK.get(a.compound[lap + 1], np.nan),
                    "race_progress": lap / max_lap,
                    "pace_diff_s": pace_difference(a, r, lap),
                }
                if not resp:
                    ex["unresolved_rival_never_stopped"] += 1
                    rows.append(
                        {
                            **base,
                            "resolved": False,
                            "success": np.nan,
                            "gain_s": np.nan,
                            "response_lag": np.nan,
                        }
                    )
                    continue
                m = lap + resp[0] + 1
                d_m = a.clock[m] - r.clock[m]
                if np.isnan(d_m):
                    ex["no_valid_clock"] += 1
                    continue
                rows.append(
                    {
                        **base,
                        "resolved": True,
                        "success": int(d_m < 0),
                        "gain_s": float(gap0 - d_m),
                        "response_lag": resp[0],
                    }
                )
    return pd.DataFrame(rows, columns=ATTEMPT_COLUMNS), ex


def build_label_audit(df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Re-create the repo's label for green-flag stops and tag what can flip it.

    Green means no track-status codes 4-7 on the driver's laps L-2..L+2 (the
    window dbt uses). ``label`` is 1 when Position at L+``horizon`` is better
    than at L. The tags are computed from laps AFTER the decision point, so
    they explain the label; they are not features.
    """
    idx = RaceIndex(df)
    rows = []
    for (year, rnd), names in idx.by_race.items():
        max_lap = idx.max_lap[(year, rnd)]
        for drv in names:
            a = idx.get(year, rnd, drv)
            for lap in _stop_laps(a):
                if lap < 2 or lap + horizon > max_lap:
                    continue
                if _neutralised(a, lap - 2, lap + 2):
                    continue
                p_in, p_after, p_prev = a.pos[lap], a.pos[lap + horizon], a.pos[lap - 1]
                if np.isnan(p_in) or np.isnan(p_after) or np.isnan(p_prev):
                    continue
                ahead = [
                    d
                    for d in idx.by_race[(year, rnd)]
                    if d != drv and idx.get(year, rnd, d).pos[lap] < p_in
                ]
                ahead_stop = 0
                ahead_stop_prev = 0
                ahead_retired = 0
                ahead_prev = [
                    d
                    for d in idx.by_race[(year, rnd)]
                    if d != drv and idx.get(year, rnd, d).pos[lap - 1] < p_prev
                ]
                for d in ahead_prev:
                    o = idx.get(year, rnd, d)
                    if any(o.pit_in[lap + j] for j in range(1, horizon) if lap + j <= max_lap):
                        ahead_stop_prev += 1
                for d in ahead:
                    o = idx.get(year, rnd, d)
                    if any(o.pit_in[lap + j] for j in range(1, horizon) if lap + j <= max_lap):
                        ahead_stop += 1
                    if o.last_lap < lap + horizon and o.last_lap < max_lap:
                        ahead_retired += 1
                gap_ahead = np.nan
                if p_prev > 1:
                    front = idx.driver_at_position(year, rnd, lap - 1, int(p_prev) - 1)
                    if front is not None:
                        gap_ahead = a.clock[lap - 1] - idx.get(year, rnd, front).clock[lap - 1]
                rows.append(
                    {
                        "Year": year,
                        "Round": rnd,
                        "driver": drv,
                        "gap_ahead_prev_s": float(gap_ahead),
                        "n_ahead_stop_next4_prev": ahead_stop_prev,
                        "stop_lap": lap,
                        "label": int(p_after < p_in),
                        "pos_before": float(p_prev),
                        "pos_in": float(p_in),
                        "n_ahead_stop_next4": ahead_stop,
                        "n_ahead_retired": ahead_retired,
                        "neutralised_late": _neutralised(a, lap + 3, lap + horizon),
                    }
                )
    return pd.DataFrame(rows)
