"""Simulator benchmark on every race, plus three race retrospectives.

For every race in the warehouse we:
  1. Take the classified finishers (completed >= 90% of the winner's laps),
     their lap-1 order, their actual pit laps and compounds, and their
     tyre-corrected race pace.
  2. Run the Monte Carlo simulator with those strategies.
  3. Score the simulator's expected finishing position against the actual
     order, and compare with a baseline that keeps the lap-1 order.

The overtaking threshold of each race is chosen leave-one-race-out: the value
from OVERTAKE_GRID that gives the lowest simulator MAE on the *other* races at
the same circuit (all other races when the circuit has no other race). The
race being scored never tunes its own parameter.

What the simulator is told with hindsight (the baseline gets the same
drivers): who finished, each driver's actual pit laps and compounds, and each
driver's race pace. It is not told the finishing order or when Safety Cars
came out. So this tests "outcome given the strategies", not strategy choice.

Outputs:
  docs/simulator_benchmark.json             headline numbers (README block)
  docs/writeups/retrospective_<race>.md     three highlighted races
  data/processed/retrospective.json         per-race detail
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pitwall.config import DUCKDB_PATH, PROCESSED_DIR
from pitwall.features.undercut import build_features
from pitwall.metrics_report import SIMULATOR_PATH, SIMULATOR_SCHEMA_VERSION, validate_simulator
from pitwall.models.degradation_curve import DegradationModel
from pitwall.models.undercut_classifier import FEATURE_COLS
from pitwall.simulation.race_simulator import DriverPlan, RaceConfig, RaceSimulator
from pitwall.viz.driver_names import driver_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WRITEUPS_DIR = PROJECT_ROOT / "docs" / "writeups"

OVERTAKE_GRID_S = (0.0, 0.1, 0.2, 0.5, 1.0, 1.5, 2.5)
CLASSIFIED_SHARE = 0.9  # FIA rule: classified if >= 90% of the winner's laps
TUNE_N_SIM = 200
EVAL_N_SIM = 1000
DEFAULT_PIT_LOSS_S = 22.0
SEED = 42

# fact_lap column names -> the names build_features expects (as in training).
FEATURE_RENAME = {
    "year": "Year",
    "round_num": "Round",
    "driver_code": "Driver",
    "circuit_name": "CircuitName",
    "stint": "Stint",
    "lap_number": "LapNumber",
    "stint_position": "StintPosition",
    "compound": "Compound",
    "lap_time_s": "LapTimeSeconds",
    "lap_time_fuel_corrected_s": "LapTimeFuelCorrected",
    "is_clean_lap": "IsCleanLap",
    "position": "Position",
}


@dataclass
class RaceCase:
    year: int
    round_num: int
    name: str
    story: str  # one-line narrative


RACES: list[RaceCase] = [
    RaceCase(
        year=2024,
        round_num=8,
        name="Monaco Grand Prix",
        story="Leclerc won from pole. A lap-1 red flag let teams change tyres for free, "
        "so most of the field ran to the end without a green-flag stop.",
    ),
    RaceCase(
        year=2024,
        round_num=13,
        name="Hungarian Grand Prix",
        story="Piastri led from lap 1, Norris moved ahead through the final round of "
        "stops, and McLaren team orders gave the win back to Piastri.",
    ),
    RaceCase(
        year=2024,
        round_num=16,
        name="Italian Grand Prix",
        story="Leclerc won on a one-stop while both McLarens stopped twice.",
    ),
]


# ============================================================
# Data
# ============================================================


def load_warehouse() -> tuple[pd.DataFrame, pd.DataFrame]:
    import duckdb

    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        laps = con.execute("select * from fact_lap").df()
        pits = con.execute("select * from fact_pit_stop").df()
    return laps, pits


def classified_finishers(race: pd.DataFrame) -> pd.DataFrame:
    """One row per classified driver: actual rank and lap-1 rank, both 1..n."""
    per = race.groupby("driver_code").agg(laps=("lap_number", "max"))
    per = per[per["laps"] >= CLASSIFIED_SHARE * per["laps"].max()]
    with_pos = race[race["position"].notna() & race["driver_code"].isin(per.index)]
    last = with_pos.sort_values("lap_number").groupby("driver_code").tail(1)
    first = with_pos.sort_values("lap_number").groupby("driver_code").head(1)
    out = per.join(last.set_index("driver_code")["position"].rename("last_pos"))
    out = out.join(first.set_index("driver_code")["position"].rename("start_pos"))
    out = out.dropna(subset=["last_pos", "start_pos"])
    out = out.sort_values(["laps", "last_pos"], ascending=[False, True])
    out["actual"] = np.arange(1, len(out) + 1)
    out["start"] = out["start_pos"].rank(method="first").astype(int)
    return out


def race_pace(race: pd.DataFrame, deg: DegradationModel, circuit: str) -> pd.Series:
    """Median fuel-corrected clean-lap pace per driver with tyre wear removed."""
    clean = race[race["is_clean_lap"] & (race["stint_position"] > 1)].copy()
    if clean.empty:
        return pd.Series(dtype=float)
    wear = np.zeros(len(clean))
    for compound, idx in clean.groupby("compound").groups.items():
        ages = clean.loc[idx, "stint_position"].to_numpy(dtype=float)
        delta = deg.predict_delta(str(compound), circuit, ages)
        wear[clean.index.get_indexer(idx)] = np.nan_to_num(delta, nan=0.0)
    clean["pace"] = clean["lap_time_fuel_corrected_s"] - wear
    return clean.groupby("driver_code")["pace"].median()


def strategies(race: pd.DataFrame) -> dict[str, tuple[list[int], list[str]]]:
    """Pit laps (last lap of each stint but the final one) and compounds."""
    out = {}
    stints = (
        race.groupby(["driver_code", "stint"])
        .agg(last_lap=("lap_number", "max"), compound=("compound", "max"))
        .reset_index()
        .sort_values(["driver_code", "stint"])
    )
    for drv, g in stints.groupby("driver_code"):
        pit_laps = g["last_lap"].iloc[:-1].astype(int).tolist()
        compounds = g["compound"].fillna("MEDIUM").astype(str).str.upper().tolist()
        out[str(drv)] = (pit_laps, compounds)
    return out


@dataclass
class RaceInput:
    year: int
    round_num: int
    circuit: str
    total_laps: int
    finishers: pd.DataFrame  # index driver_code; actual, start
    plans: list[DriverPlan]
    pit_loss_s: float


def build_race_input(
    race: pd.DataFrame, deg: DegradationModel, pit_loss_s: float
) -> RaceInput | None:
    circuit = str(race["circuit_name"].iloc[0])
    fin = classified_finishers(race)
    pace = race_pace(race, deg, circuit)
    strat = strategies(race)
    fin = fin[fin.index.isin(pace.index) & fin.index.isin(list(strat))]
    if len(fin) < 5:
        return None
    # Re-rank after dropping drivers without pace so both methods score 1..n.
    fin = fin.assign(
        actual=fin["actual"].rank(method="first").astype(int),
        start=fin["start"].rank(method="first").astype(int),
    )
    total_laps = int(race["lap_number"].max())
    plans = []
    for drv, row in fin.iterrows():
        pit_laps, compounds = strat[str(drv)]
        pit_laps = [p for p in pit_laps if p < total_laps]
        compounds = compounds[: len(pit_laps) + 1]
        plans.append(
            DriverPlan(
                code=str(drv),
                grid=int(row["start"]),
                base_pace_s=float(pace[drv]),
                pit_laps=pit_laps,
                compounds=compounds,
                pit_loss_s=pit_loss_s,
            )
        )
    return RaceInput(
        year=int(race["year"].iloc[0]),
        round_num=int(race["round_num"].iloc[0]),
        circuit=circuit,
        total_laps=total_laps,
        finishers=fin,
        plans=plans,
        pit_loss_s=pit_loss_s,
    )


def sc_periods(race: pd.DataFrame) -> int:
    """Number of Safety Car periods: runs of consecutive laps whose status has a 4."""
    status = race.groupby("lap_number")["track_status"].agg(lambda s: any("4" in str(v) for v in s))
    on = status.sort_index().to_numpy()
    return int(np.sum(on[1:] & ~on[:-1]) + (1 if len(on) and on[0] else 0))


def leave_one_out_mean(values: dict[tuple[int, int], float], key: tuple[int, int]) -> float:
    others = [v for k, v in values.items() if k != key and np.isfinite(v)]
    return float(np.mean(others)) if others else float("nan")


# ============================================================
# Scoring
# ============================================================


def simulate(
    ri: RaceInput,
    deg: DegradationModel,
    overtake_s: float,
    sc_rate: float,
    sc_factor: float,
    n_sim: int,
) -> pd.Series:
    """Expected finishing position per driver."""
    cfg = RaceConfig(
        circuit=ri.circuit,
        total_laps=ri.total_laps,
        sc_rate_per_race=sc_rate,
        sc_pit_loss_factor=sc_factor,
        overtake_difficulty_s=overtake_s,
    )
    res = RaceSimulator(deg, cfg, seed=SEED).run(ri.plans, n_sim=n_sim)
    return res.positions.mean()


def mae(pred: pd.Series, actual: pd.Series) -> float:
    return float((pred.reindex(actual.index) - actual).abs().mean())


# ============================================================
# Markdown
# ============================================================


def write_markdown(case: RaceCase, r: dict, path: Path) -> None:
    lines = [
        f"# {case.name} {case.year} - retrospective",
        "",
        f"> {case.story}",
        "",
        f"- Total laps: **{r['total_laps']}**",
        f"- Green-flag pit loss used (median at this circuit in other races): "
        f"**{r['pit_loss_s']:.2f} s**",
        f"- Overtaking threshold (tuned on other races, see below): "
        f"**{r['overtake_difficulty_s']:.1f} s/lap**",
        f"- Classified finishers modelled: **{r['n_drivers']}**",
        f"- **Simulator MAE: {r['sim_mae']:.2f} positions. Lap-1-order baseline MAE: "
        f"{r['baseline_mae']:.2f}. Pace-order baseline MAE: {r['pace_rank_mae']:.2f}.**",
        "",
        "## Simulator vs actual (classified finishers, re-ranked)",
        "",
        "| Actual | Driver | Lap-1 order | Predicted (mean) | Abs. error | Baseline error | Pits |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in r["drivers"]:
        lines.append(
            f"| {d['actual']} | {driver_name(d['driver_code'])} | {d['start']} | "
            f"{d['predicted']:.2f} | {abs(d['predicted'] - d['actual']):.2f} | "
            f"{abs(d['start'] - d['actual'])} | {d['n_pits']} |"
        )
    if r["pit_classifier_examples"]:
        lines += [
            "",
            "## Undercut classifier on the actual green-flag stops",
            "",
            "Calibrated LightGBM probability of gaining a position within 5 laps. "
            "`Label=1` means the stop did.",
            "",
            "| Driver | Pit lap | Predicted P(gain) | Actual label |",
            "|---|---|---|---|",
        ]
        for e in r["pit_classifier_examples"]:
            lines.append(
                f"| {driver_name(e['driver_code'])} | {int(e['pit_lap'])} | "
                f"{e['prob_gain']:.3f} | {'yes' if e['label'] == 1 else 'no'} |"
            )
    lines += [
        "",
        "## How to read this",
        "",
        "- All three methods see the same classified finishers. The lap-1 baseline predicts "
        "that the lap-1 order holds. The pace baseline sorts drivers by race pace. The simulator replays each driver's actual pit laps and "
        "compounds with modelled tyre wear, pit loss, random Safety Cars and a track-position "
        "rule: a car only passes if it is at least the overtaking threshold faster on that lap.",
        "- The simulator is given hindsight on who finished, the strategies that were run and "
        "each driver's race pace. It is not given the result or the real Safety Car laps.",
        "- The overtaking threshold for this race was picked from "
        f"{', '.join(f'{v:g}' for v in OVERTAKE_GRID_S)} s on the other races at this circuit "
        "(all other races if there are none), never on this race.",
        "",
        "_Generated by `scripts/race_retrospective.py` from the current warehouse and models._",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def writeup_path(case: RaceCase) -> Path:
    slug = case.name.lower().replace(" ", "_").replace("grand_prix", "gp")
    return WRITEUPS_DIR / f"retrospective_{case.year}_{case.round_num:02d}_{slug}.md"


# ============================================================
# Main
# ============================================================


def classifier_examples(
    case: RaceCase, laps: pd.DataFrame, pits: pd.DataFrame, deg: DegradationModel, clf
) -> list[dict]:
    race_pits = pits[
        (pits["year"] == case.year)
        & (pits["round_num"] == case.round_num)
        & (pits["pit_type"] == "GREEN")
    ]
    if race_pits.empty:
        return []
    feats = build_features(laps.rename(columns=FEATURE_RENAME), race_pits, deg)
    if feats.empty:
        return []
    out = feats[["driver_code", "pit_lap", "label"]].copy()
    out["prob_gain"] = clf.predict_proba(feats[FEATURE_COLS])
    return out.sort_values("pit_lap").head(8).to_dict("records")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval-n-sim", type=int, default=EVAL_N_SIM)
    parser.add_argument("--tune-n-sim", type=int, default=TUNE_N_SIM)
    args = parser.parse_args(argv)
    if not 1 <= args.tune_n_sim <= 10_000 or not 1 <= args.eval_n_sim <= 10_000:
        parser.error("--tune-n-sim and --eval-n-sim must be in [1, 10000]")

    print("Loading models and warehouse...")
    # joblib files are produced locally by scripts/train_and_validate.py and
    # never downloaded; only load artifacts you built yourself.
    deg = joblib.load(PROCESSED_DIR / "degradation_model.joblib")
    clf = joblib.load(PROCESSED_DIR / "undercut_classifier.joblib")
    laps, pits = load_warehouse()

    green = pits[pits["pit_type"] == "GREEN"]
    sc_field = pits.loc[pits["pit_type"] == "SC", "field_pit_loss_s"].dropna()
    green_field = green["field_pit_loss_s"].dropna()
    # SC stop cost relative to a green stop, both on the field-relative measure.
    sc_factor = float(np.clip(sc_field.median() / green_field.median(), 0.0, 1.0))
    print(f"  SC pit-loss factor (median SC / median GREEN, field-relative): {sc_factor:.2f}")

    races = {k: g for k, g in laps.groupby(["year", "round_num"])}
    race_pit_loss = green.groupby(["year", "round_num"])["pit_loss_s"].median().to_dict()
    sc_counts = {k: float(sc_periods(g)) for k, g in races.items()}
    circuit_of = {k: str(g["circuit_name"].iloc[0]) for k, g in races.items()}

    # ---- Inputs per race (pit loss from other races at the same circuit) ----
    inputs: dict[tuple[int, int], RaceInput] = {}
    for key, race in races.items():
        same = {k: v for k, v in race_pit_loss.items() if circuit_of.get(k) == circuit_of[key]}
        pit_loss = leave_one_out_mean(same, key)
        if not np.isfinite(pit_loss):
            pit_loss = leave_one_out_mean(race_pit_loss, key)
        ri = build_race_input(race, deg, pit_loss if np.isfinite(pit_loss) else DEFAULT_PIT_LOSS_S)
        if ri is not None:
            inputs[key] = ri
    print(f"  {len(inputs)} of {len(races)} races have >= 5 classified finishers with pace")

    # ---- Tuning pass: simulator MAE for every race at every threshold ----
    print(f"Tuning pass: {len(OVERTAKE_GRID_S)} thresholds x {len(inputs)} races...")
    grid_mae: dict[float, dict[tuple[int, int], float]] = {v: {} for v in OVERTAKE_GRID_S}
    for key, ri in inputs.items():
        sc_rate = leave_one_out_mean(sc_counts, key)
        for v in OVERTAKE_GRID_S:
            pred = simulate(ri, deg, v, sc_rate, sc_factor, args.tune_n_sim)
            grid_mae[v][key] = mae(pred, ri.finishers["actual"])

    # ---- Evaluation pass with leave-one-race-out thresholds ----
    print("Evaluation pass...")
    per_race = []
    for key, ri in inputs.items():
        same_circuit = [k for k in inputs if k != key and circuit_of[k] == ri.circuit]
        pool = same_circuit or [k for k in inputs if k != key]
        chosen = min(OVERTAKE_GRID_S, key=lambda v: np.mean([grid_mae[v][k] for k in pool]))
        sc_rate = leave_one_out_mean(sc_counts, key)
        pred = simulate(ri, deg, chosen, sc_rate, sc_factor, args.eval_n_sim)
        fin = ri.finishers
        per_race.append(
            {
                "year": ri.year,
                "round_num": ri.round_num,
                "race": ri.circuit,
                "total_laps": ri.total_laps,
                "n_drivers": len(fin),
                "pit_loss_s": ri.pit_loss_s,
                "overtake_difficulty_s": chosen,
                "tuned_on": "same circuit" if same_circuit else "all other races",
                "sc_rate_per_race": sc_rate,
                "sim_mae": mae(pred, fin["actual"]),
                "baseline_mae": mae(fin["start"].astype(float), fin["actual"]),
                "pace_rank_mae": mae(
                    pd.Series({p.code: p.base_pace_s for p in ri.plans}).rank(method="first"),
                    fin["actual"],
                ),
                "drivers": [
                    {
                        "driver_code": str(drv),
                        "actual": int(row["actual"]),
                        "start": int(row["start"]),
                        "predicted": float(pred[drv]),
                        "n_pits": len(next(p.pit_laps for p in ri.plans if p.code == drv)),
                    }
                    for drv, row in fin.sort_values("actual").iterrows()
                ],
            }
        )

    df = pd.DataFrame(per_race)
    diff = df["sim_mae"] - df["baseline_mae"]
    tol = 0.005  # positions; differences below this count as ties
    print(
        f"\nAll {len(df)} races: simulator MAE {df['sim_mae'].mean():.2f}, "
        f"lap-1 baseline MAE {df['baseline_mae'].mean():.2f}; simulator better in "
        f"{int((diff < -tol).sum())}, worse in {int((diff > tol).sum())}. "
        f"Pace-order baseline MAE {df['pace_rank_mae'].mean():.2f}."
    )

    # ---- Highlighted races ----
    WRITEUPS_DIR.mkdir(parents=True, exist_ok=True)
    highlighted = []
    for case in RACES:
        match = [r for r in per_race if (r["year"], r["round_num"]) == (case.year, case.round_num)]
        if not match:
            print(f"  {case.year} {case.name}: not in warehouse, skipped")
            continue
        r = match[0]
        r["pit_classifier_examples"] = classifier_examples(case, laps, pits, deg, clf)
        write_markdown(case, r, writeup_path(case))
        print(
            f"  {case.year} {case.name}: simulator {r['sim_mae']:.2f} vs baseline "
            f"{r['baseline_mae']:.2f} (threshold {r['overtake_difficulty_s']} s)"
        )
        highlighted.append(
            {
                k: r[k]
                for k in (
                    "year",
                    "race",
                    "n_drivers",
                    "sim_mae",
                    "baseline_mae",
                    "pace_rank_mae",
                    "overtake_difficulty_s",
                )
            }
        )

    bench = {
        "schema_version": SIMULATOR_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "scripts/race_retrospective.py",
        "n_sim": args.eval_n_sim,
        "overtake_grid_s": list(OVERTAKE_GRID_S),
        "sc_pit_loss_factor": sc_factor,
        "all_races": {
            "n_races": len(df),
            "sim_mae_mean": float(df["sim_mae"].mean()),
            "baseline_mae_mean": float(df["baseline_mae"].mean()),
            "n_sim_better": int((diff < -tol).sum()),
            "n_baseline_better": int((diff > tol).sum()),
            "n_tied": int((diff.abs() <= tol).sum()),
            "pace_rank_mae_mean": float(df["pace_rank_mae"].mean()),
            "n_sim_better_than_pace_rank": int((df["sim_mae"] < df["pace_rank_mae"] - tol).sum()),
        },
        "highlighted": highlighted,
    }
    SIMULATOR_PATH.write_text(json.dumps(validate_simulator(bench), indent=2) + "\n")
    (PROCESSED_DIR / "retrospective.json").write_text(json.dumps(per_race, indent=2, default=str))
    print(f"Wrote {SIMULATOR_PATH.relative_to(PROJECT_ROOT)} and data/processed/retrospective.json")


if __name__ == "__main__":
    main()
