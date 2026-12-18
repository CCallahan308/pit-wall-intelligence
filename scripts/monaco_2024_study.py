"""Compute every number quoted in docs/writeups/2024_monaco_strategy.md.

Reads the DuckDB warehouse, the trained degradation model and
data/processed/retrospective.json (run `make retrospective` first), and writes
docs/writeups/data/monaco_2024.json. The write-up itself is rendered from
docs/writeups/2024_monaco_strategy.template.md by
`scripts/render_undercut_writeup.py --writeup monaco_2024`.

    uv run python scripts/monaco_2024_study.py
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from pitwall.config import DUCKDB_PATH, PROCESSED_DIR
from pitwall.models.degradation_curve import DegradationModel
from pitwall.simulation.race_simulator import RaceConfig, RaceSimulator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import race_retrospective as rr  # sibling script, same data rules

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "writeups" / "data" / "monaco_2024.json"
YEAR, ROUND, CIRCUIT = 2024, 8, "Monaco Grand Prix"
N_BOOT = 2000
N_SIM = 2000
SEED = 42


def _ci(x: np.ndarray, rng: np.random.Generator) -> dict:
    """Median with a bootstrap 95% CI of the median."""
    boot = np.median(rng.choice(x, size=(N_BOOT, len(x)), replace=True), axis=1)
    return {
        "est": float(np.median(x)),
        "lo": float(np.percentile(boot, 2.5)),
        "hi": float(np.percentile(boot, 97.5)),
        "n": len(x),
    }


def pit_loss(con: duckdb.DuckDBPyConnection, rng: np.random.Generator) -> dict:
    df = con.execute(
        "select year, pit_loss_s from fact_pit_stop where circuit_name = ? and pit_type = 'GREEN'",
        [CIRCUIT],
    ).df()
    if len(df) < 5:
        raise SystemExit(f"only {len(df)} green-flag Monaco stops in the warehouse")
    everywhere = con.execute(
        "select median(pit_loss_s) from fact_pit_stop where pit_type = 'GREEN'"
    ).fetchone()
    if everywhere is None or everywhere[0] is None:
        raise SystemExit("no green-flag stops in the warehouse")
    return {
        "all_monaco": _ci(df["pit_loss_s"].to_numpy(), rng),
        "all_circuits_median_s": float(everywhere[0]),
        "years": sorted(int(y) for y in df["year"].unique()),
    }


def tyre_choices(race: pd.DataFrame) -> dict:
    """Compound each driver ran from their first recorded lap (after the red flag)."""
    first = race.sort_values("lap_number").groupby("driver_code").head(1)
    counts = first["compound"].str.upper().value_counts().to_dict()
    starters = int(race["driver_code"].nunique())
    one_stint = race.groupby("driver_code")["stint"].nunique().eq(1)
    return {
        "first_recorded_lap": int(race["lap_number"].min()),
        "n_drivers_with_laps": starters,
        "n_on_hard": int(counts.get("HARD", 0)),
        "n_on_medium": int(counts.get("MEDIUM", 0)),
        "n_no_further_stop": int(one_stint.sum()),
    }


def hard_wear(race: pd.DataFrame, deg: DegradationModel) -> dict:
    """Model and measured pace loss of a hard tyre between early and late stint."""
    early, late = (5, 15), (65, 75)
    model = deg.predict_delta("HARD", CIRCUIT, np.array([10.0, 70.0]))
    hard = race[(race["compound"].str.upper() == "HARD") & race["is_clean_lap"]]
    rows = []
    for _, g in hard.groupby("driver_code"):
        a = g[g["stint_position"].between(*early)]["lap_time_fuel_corrected_s"]
        b = g[g["stint_position"].between(*late)]["lap_time_fuel_corrected_s"]
        if len(a) >= 5 and len(b) >= 5:
            rows.append(float(b.median() - a.median()))
    if not rows:
        raise SystemExit("no hard-tyre driver with enough clean laps early and late")
    return {
        "model_delta_age10_to_70_s": float(model[1] - model[0]),
        "measured_median_delta_s": float(np.median(rows)),
        "measured_n_drivers": len(rows),
    }


def fresh_tyre_gain(deg: DegradationModel, total_laps: int, pit_lap: int) -> float:
    """Total time a fresh hard saves over the rest of the race vs staying out."""
    stay = np.arange(pit_lap, total_laps, dtype=float)  # ages if no stop (stint from lap 2)
    fresh = np.arange(1, total_laps - pit_lap + 1, dtype=float)
    gain = deg.predict_delta("HARD", CIRCUIT, stay) - deg.predict_delta("HARD", CIRCUIT, fresh)
    return float(np.nansum(gain))


def stops(race: pd.DataFrame) -> list[dict]:
    """Drivers who stopped under green after the restart, with compounds."""
    out = []
    for drv, g in race.groupby("driver_code"):
        st = g.groupby("stint").agg(last=("lap_number", "max"), comp=("compound", "max"))
        if len(st) < 2:
            continue
        out.append(
            {
                "driver_code": str(drv),
                "pit_laps": [int(x) for x in st["last"].iloc[:-1]],
                "compounds": [str(c).upper() for c in st["comp"]],
            }
        )
    return out


def stops_markdown(rows: list[dict]) -> str:
    lines = ["| Driver | In-lap(s) | Compounds |", "|---|---|---|"]
    for r in rows:
        laps = ", ".join(str(x) for x in r["pit_laps"])
        lines.append(f"| {r['driver_code']} | {laps} | {' > '.join(r['compounds'])} |")
    return "\n".join(lines)


def russell(race_input: rr.RaceInput, deg: DegradationModel, bench_row: dict) -> dict:
    cfg = RaceConfig(
        circuit=CIRCUIT,
        total_laps=race_input.total_laps,
        sc_rate_per_race=bench_row["sc_rate_per_race"],
        sc_pit_loss_factor=bench_row["sc_pit_loss_factor"],
        overtake_difficulty_s=bench_row["overtake_difficulty_s"],
    )
    res = RaceSimulator(deg, cfg, seed=SEED).run(race_input.plans, n_sim=N_SIM)
    pos = res.positions["RUS"]
    plan = next(p for p in race_input.plans if p.code == "RUS")
    fin = race_input.finishers.loc["RUS"]
    return {
        "n_pits": len(plan.pit_laps),
        "compound": plan.compounds[0],
        "sim_median": float(pos.median()),
        "sim_q25": float(pos.quantile(0.25)),
        "sim_q75": float(pos.quantile(0.75)),
        "actual_among_classified": int(fin["actual"]),
        "start_among_classified": int(fin["start"]),
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    # Locally built by train_and_validate.py; never load downloaded joblib files.
    deg: DegradationModel = joblib.load(PROCESSED_DIR / "degradation_model.joblib")
    per_race = json.loads((PROCESSED_DIR / "retrospective.json").read_text())
    bench = json.loads(rr.SIMULATOR_PATH.read_text())
    row = next(r for r in per_race if (r["year"], r["round_num"]) == (YEAR, ROUND))
    row["sc_pit_loss_factor"] = bench["sc_pit_loss_factor"]

    with duckdb.connect(str(DUCKDB_PATH), read_only=True) as con:
        race = con.execute(
            "select * from fact_lap where year = ? and round_num = ?", [YEAR, ROUND]
        ).df()
        loss = pit_loss(con, rng)

    ri = rr.build_race_input(race, deg, row["pit_loss_s"])
    if ri is None:
        raise SystemExit("Monaco 2024 has too few classified finishers in the warehouse")
    total = int(race["lap_number"].max())
    gain_lap40 = fresh_tyre_gain(deg, total, 40)

    data = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": "scripts/monaco_2024_study.py",
        "total_laps": total,
        "pit_loss": loss,
        "tyres": tyre_choices(race),
        "hard_wear": hard_wear(race, deg),
        "fresh_hard_gain_if_stop_lap40_s": gain_lap40,
        "green_stops": stops(race),
        "green_stops_md": stops_markdown(stops(race)),
        "n_same_place": int((ri.finishers["actual"] == ri.finishers["start"]).sum()),
        "top5_same_place": bool(
            (
                ri.finishers.query("start <= 5")["actual"]
                == ri.finishers.query("start <= 5")["start"]
            ).all()
        ),
        "n_classified": len(ri.finishers),
        "perez_laps_recorded": int((race["driver_code"] == "PER").sum()),
        "russell": russell(ri, deg, row),
        "simulator": {
            "sim_mae": row["sim_mae"],
            "baseline_mae": row["baseline_mae"],
            "pace_rank_mae": row["pace_rank_mae"],
            "overtake_difficulty_s": row["overtake_difficulty_s"],
            "pit_loss_used_s": row["pit_loss_s"],
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
