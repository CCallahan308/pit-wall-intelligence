"""Single source of truth for the model numbers quoted in the README and docs.

`scripts/train_and_validate.py` writes `docs/metrics.json` (dataset, undercut
classifier, degradation, pit cost, pit cost by regime).
`scripts/race_retrospective.py` writes `docs/simulator_benchmark.json`.
`scripts/render_readme_metrics.py` renders both into generated blocks in the
README and the docs listed in `GENERATED_DOCS`. `tests/test_metrics_report.py`
fails if any block and its JSON source disagree, so they cannot drift apart.

Number formats in the rendered tables:
  AUC        3 decimals
  Brier      4 decimals
  log loss   3 decimals
  base rate  percent, 1 decimal
  seconds    2 decimals (pit loss, MAE)
  positions  2 decimals
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "docs" / "metrics.json"
SIMULATOR_PATH = PROJECT_ROOT / "docs" / "simulator_benchmark.json"
README_PATH = PROJECT_ROOT / "README.md"

START_MARKER = "<!-- metrics:start (generated from docs/metrics.json; do not edit by hand) -->"
END_MARKER = "<!-- metrics:end -->"

SCHEMA_VERSION = 2
SIMULATOR_SCHEMA_VERSION = 1
GREEN_FILTER = "pit_type == 'GREEN'"
PROVENANCE_VALUES = ("rerun", "transcribed")


class MetricsError(ValueError):
    """Raised when docs/metrics.json is missing a field or holds an invalid value."""


# ============================================================
# Validation
# ============================================================


def _require(d: dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise MetricsError(f"{where}: missing '{key}'")
    return d[key]


def _unit_interval(value: Any, where: str) -> float:
    """A finite float in [0, 1]. Rejects None, NaN, inf, bools and strings."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MetricsError(f"{where}: expected a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise MetricsError(f"{where}: {v} is not a finite value in [0, 1]")
    return v


def _non_negative_finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MetricsError(f"{where}: expected a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v < 0:
        raise MetricsError(f"{where}: {v} is not a finite non-negative value")
    return v


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MetricsError(f"{where}: expected a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise MetricsError(f"{where}: {v} is not finite")
    return v


def _rows(value: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value or not all(isinstance(r, dict) for r in value):
        raise MetricsError(f"{where}: expected a non-empty list of objects")
    return value


def _name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise MetricsError(f"{where}: expected a non-empty string")
    return value


def _optional_count(value: Any, where: str) -> int | None:
    """None means 'not recorded'. Otherwise a non-negative int."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MetricsError(f"{where}: expected a non-negative integer or null, got {value!r}")
    return int(value)


def validate_metrics(m: dict[str, Any]) -> dict[str, Any]:
    """Check structure and value ranges. Returns m unchanged if valid."""
    if _require(m, "schema_version", "root") != SCHEMA_VERSION:
        raise MetricsError(f"root: schema_version must be {SCHEMA_VERSION}")
    if _require(m, "provenance", "root") not in PROVENANCE_VALUES:
        raise MetricsError(f"root: provenance must be one of {PROVENANCE_VALUES}")
    _require(m, "generated_at_utc", "root")

    ds = _require(m, "dataset", "root")
    seasons = _require(ds, "seasons", "dataset")
    if not seasons or not all(isinstance(s, int) for s in seasons):
        raise MetricsError("dataset.seasons: expected a non-empty list of years")
    for key in ("n_races", "n_lap_rows", "n_stints", "n_pit_stops", "n_circuits"):
        _optional_count(_require(ds, key, "dataset"), f"dataset.{key}")

    uc = _require(m, "undercut", "root")
    _unit_interval(_require(uc, "base_rate", "undercut"), "undercut.base_rate")
    for key in ("n_examples", "n_train", "n_test", "n_train_races", "n_test_races"):
        _optional_count(_require(uc, key, "undercut"), f"undercut.{key}")
    _unit_interval(_require(uc, "cv_auc_mean", "undercut"), "undercut.cv_auc_mean")
    _non_negative_finite(_require(uc, "cv_auc_std", "undercut"), "undercut.cv_auc_std")

    models = _require(uc, "models", "undercut")
    if not models:
        raise MetricsError("undercut.models: empty")
    for i, row in enumerate(models):
        where = f"undercut.models[{i}]"
        name = _require(row, "name", where)
        if not isinstance(name, str) or not name:
            raise MetricsError(f"{where}.name: expected a non-empty string")
        _unit_interval(_require(row, "auc", where), f"{where}.auc")
        _unit_interval(_require(row, "brier", where), f"{where}.brier")
        _non_negative_finite(_require(row, "log_loss", where), f"{where}.log_loss")

    _validate_degradation(_require(m, "degradation", "root"))
    _validate_pit_cost(_require(m, "pit_cost", "root"))
    _validate_pit_regimes(_require(m, "pit_regimes", "root"))
    return m


def _validate_degradation(dg: dict[str, Any]) -> None:
    for key in ("within_mae_s", "loco_median_mae_s"):
        _non_negative_finite(_require(dg, key, "degradation"), f"degradation.{key}")
    iqr = _require(dg, "loco_iqr_s", "degradation")
    if not isinstance(iqr, list) or len(iqr) != 2:
        raise MetricsError("degradation.loco_iqr_s: expected [low, high]")
    low, high = (_non_negative_finite(v, "degradation.loco_iqr_s") for v in iqr)
    if low > high:
        raise MetricsError("degradation.loco_iqr_s: low > high")
    for key in (
        "n_test_laps_within",
        "n_loco_circuits",
        "n_circuit_curves",
        "n_compound_fallback_curves",
    ):
        _optional_count(_require(dg, key, "degradation"), f"degradation.{key}")
    for key in ("loco_hardest", "loco_easiest"):
        for i, row in enumerate(_rows(_require(dg, key, "degradation"), f"degradation.{key}")):
            where = f"degradation.{key}[{i}]"
            _name(_require(row, "circuit", where), f"{where}.circuit")
            _non_negative_finite(_require(row, "mae_s", where), f"{where}.mae_s")


def _validate_pit_cost(pc: dict[str, Any]) -> None:
    _name(_require(pc, "stop_filter", "pit_cost"), "pit_cost.stop_filter")
    _optional_count(_require(pc, "n_circuits", "pit_cost"), "pit_cost.n_circuits")
    for key in ("fastest", "slowest"):
        for i, row in enumerate(_rows(_require(pc, key, "pit_cost"), f"pit_cost.{key}")):
            where = f"pit_cost.{key}[{i}]"
            _name(_require(row, "circuit", where), f"{where}.circuit")
            for k in ("median_s", "ci95_low_s", "ci95_high_s"):
                _non_negative_finite(_require(row, k, where), f"{where}.{k}")
            _optional_count(_require(row, "n_stops", where), f"{where}.n_stops")


def _validate_pit_regimes(pr: dict[str, Any]) -> None:
    _name(_require(pr, "metric", "pit_regimes"), "pit_regimes.metric")
    for i, row in enumerate(_rows(_require(pr, "rows", "pit_regimes"), "pit_regimes.rows")):
        where = f"pit_regimes.rows[{i}]"
        _name(_require(row, "pit_type", where), f"{where}.pit_type")
        _optional_count(_require(row, "n_stops", where), f"{where}.n_stops")
        for k in ("min_s", "median_s", "p90_s"):
            _finite(_require(row, k, where), f"{where}.{k}")


def validate_simulator(b: dict[str, Any]) -> dict[str, Any]:
    """Check docs/simulator_benchmark.json. Returns b unchanged if valid."""
    if _require(b, "schema_version", "root") != SIMULATOR_SCHEMA_VERSION:
        raise MetricsError(f"root: schema_version must be {SIMULATOR_SCHEMA_VERSION}")
    _require(b, "generated_at_utc", "root")
    _optional_count(_require(b, "n_sim", "root"), "n_sim")
    summary = _require(b, "all_races", "root")
    for key in (
        "n_races",
        "n_sim_better",
        "n_baseline_better",
        "n_tied",
        "n_sim_better_than_pace_rank",
    ):
        _optional_count(_require(summary, key, "all_races"), f"all_races.{key}")
    for key in ("sim_mae_mean", "baseline_mae_mean", "pace_rank_mae_mean"):
        _non_negative_finite(_require(summary, key, "all_races"), f"all_races.{key}")
    for i, row in enumerate(_rows(_require(b, "highlighted", "root"), "highlighted")):
        where = f"highlighted[{i}]"
        _name(_require(row, "race", where), f"{where}.race")
        _optional_count(_require(row, "year", where), f"{where}.year")
        _optional_count(_require(row, "n_drivers", where), f"{where}.n_drivers")
        for k in ("sim_mae", "baseline_mae", "pace_rank_mae", "overtake_difficulty_s"):
            _non_negative_finite(_require(row, k, where), f"{where}.{k}")
    return b


# ============================================================
# Rendering
# ============================================================


def _count(value: int | None) -> str:
    return "n/a" if value is None else f"{value:,}"


def render_block(m: dict[str, Any]) -> str:
    """Markdown for the README, including the markers."""
    validate_metrics(m)
    ds, uc = m["dataset"], m["undercut"]
    models = uc["models"]
    seasons = ", ".join(str(s) for s in sorted(ds["seasons"]))
    date = str(m["generated_at_utc"])[:10]

    lines = [START_MARKER, ""]
    if m["provenance"] == "transcribed":
        lines += [
            "> **Not yet re-run.** These values were transcribed from the previous README "
            f"({m.get('provenance_note', 'see docs/metrics.json')}). "
            "Run `make train` to replace them with a fresh evaluation.",
            "",
        ]
    lines += [
        "Source: `docs/metrics.json`"
        + (
            f", written by `scripts/train_and_validate.py` on {date}. "
            if m["provenance"] == "rerun"
            else ". "
        )
        + f"Data: {_count(ds['n_races'])} races across seasons {seasons}: "
        f"{_count(ds['n_lap_rows'])} lap rows, {_count(ds['n_stints'])} stints, "
        f"{_count(ds['n_pit_stops'])} pit stops of all types, {_count(ds['n_circuits'])} circuits.",
        "",
        "### Undercut classifier — model comparison",
        "",
        "Group-aware split: `GroupShuffleSplit` on `(year, round_num)`, "
        f"**{_count(uc['n_train_races'])} train races, {_count(uc['n_test_races'])} test races, "
        "no race overlap.** "
        + (
            "Trained on **green-flag stops only** "
            if uc.get("training_filter") == GREEN_FILTER
            else "Trained on **all stop types** "
        )
        + f"({_count(uc['n_examples'])} stops, **base rate {uc['base_rate']:.1%}** successful "
        "undercuts)."
        + (
            " SC/VSC stops are excluded because their dynamics are categorically different."
            if uc.get("training_filter") == GREEN_FILTER
            else ""
        ),
        "",
        "| Model | AUC | Brier | Log loss |",
        "|---|---|---|---|",
    ]
    best_auc = max(models, key=lambda r: r["auc"])["name"]
    best_brier = min(models, key=lambda r: r["brier"])["name"]
    for r in models:
        auc = f"{r['auc']:.3f}"
        brier = f"{r['brier']:.4f}"
        if r["name"] == best_auc:
            auc = f"**{auc}**"
        if r["name"] == best_brier:
            brier = f"**{brier}**"
        lines.append(f"| {r['name']} | {auc} | {brier} | {r['log_loss']:.3f} |")
    lines += [
        f"| 5-fold `GroupKFold` AUC (LightGBM), mean ± std | "
        f"{uc['cv_auc_mean']:.3f} ± {uc['cv_auc_std']:.3f} | — | — |",
        "",
        f"- Best ranker (highest test AUC): **{best_auc}**.",
        f"- Best-calibrated probabilities (lowest Brier): **{best_brier}**.",
    ]
    below_chance = [r for r in models if r["auc"] < 0.5]
    for r in below_chance:
        lines.append(
            f"- **{r['name']}** has AUC {r['auc']:.3f}. An AUC under 0.5 means the model "
            "ranks stops worse than chance on this test split."
        )
    lines += ["", END_MARKER]
    return "\n".join(lines)


def replace_block(readme: str, block: str) -> str:
    """Swap the text between the markers (inclusive) for block."""
    if readme.count(START_MARKER) != 1 or readme.count(END_MARKER) != 1:
        raise MetricsError("README must contain each metrics marker exactly once")
    start = readme.index(START_MARKER)
    end = readme.index(END_MARKER) + len(END_MARKER)
    if end < start:
        raise MetricsError("README metrics end marker comes before the start marker")
    return readme[:start] + block + readme[end:]


# ============================================================
# Further generated blocks (degradation, pit cost, simulator)
# ============================================================


def section_markers(name: str, source: str = "docs/metrics.json") -> tuple[str, str]:
    """Start and end markers of the generated block called name."""
    return (
        f"<!-- metrics:{name}:start (generated from {source}; do not edit by hand) -->",
        f"<!-- metrics:{name}:end -->",
    )


def _wrap(name: str, lines: list[str], source: str = "docs/metrics.json") -> str:
    start, end = section_markers(name, source)
    return "\n".join([start, "", *lines, "", end])


def render_degradation(m: dict[str, Any]) -> str:
    validate_metrics(m)
    dg = m["degradation"]
    low, high = dg["loco_iqr_s"]
    hardest = ", ".join(f"{r['circuit']} {r['mae_s']:.1f} s" for r in dg["loco_hardest"])
    easiest = ", ".join(f"{r['circuit']} {r['mae_s']:.1f} s" for r in dg["loco_easiest"])
    return _wrap(
        "degradation",
        [
            f"{_count(dg['n_circuit_curves'])} fitted per-(compound, circuit) isotonic curves + "
            f"{_count(dg['n_compound_fallback_curves'])} compound-level fallback curves.",
            "",
            "| Metric | Value | Notes |",
            "|---|---|---|",
            f"| Within-circuit MAE | **{dg['within_mae_s']:.2f} s** | Random 20% stint holdout "
            f"({_count(dg['n_test_laps_within'])} test laps) |",
            f"| LOCO MAE (median across {_count(dg['n_loco_circuits'])} circuits) | "
            f"**{dg['loco_median_mae_s']:.2f} s** | IQR [{low:.2f}, {high:.2f}] |",
            f"| LOCO MAE, hardest circuits | {hardest} | |",
            f"| LOCO MAE, easiest circuits | {easiest} | |",
        ],
    )


def render_pit_cost(m: dict[str, Any]) -> str:
    validate_metrics(m)
    pc = m["pit_cost"]

    def row(r: dict[str, Any]) -> str:
        return (
            f"| {r['circuit']} | {r['median_s']:.2f} s | "
            f"[{r['ci95_low_s']:.2f}, {r['ci95_high_s']:.2f}] | {_count(r['n_stops'])} |"
        )

    return _wrap(
        "pit-cost",
        [
            f"Median green-flag pit loss (`pit_loss_s`, stops where `{pc['stop_filter']}`) "
            f"across {_count(pc['n_circuits'])} circuits with at least 5 such stops, with a "
            "bootstrap 95% CI of the median.",
            "",
            "| Circuit | Median | 95% CI | n stops |",
            "|---|---|---|---|",
            "| **Fastest pit lanes** | | | |",
            *[row(r) for r in pc["fastest"]],
            "| **Slowest pit lanes** | | | |",
            *[row(r) for r in pc["slowest"]],
        ],
    )


_REGIME_NOTES = {
    "GREEN": "Normal racing: full pit-loss penalty",
    "SC": "Safety Car: the field runs slowly, so the stop costs less track time",
    "VSC": "Virtual Safety Car: delta-time rule, saves less than a full SC",
    "YELLOW": "Local yellow near the stop: little effect on stop cost",
    "RED": "Tyre change around a red flag: not a normal stop",
}


def render_pit_regimes(m: dict[str, Any]) -> str:
    validate_metrics(m)
    pr = m["pit_regimes"]
    lines = [
        f"Measure: `{pr['metric']}`, the in-lap plus out-lap minus the field's median pace "
        "on the same two laps. It is comparable across regimes, unlike the green-baseline "
        "`pit_loss_s`, which charges a Safety Car stop for the slow SC laps themselves.",
        "",
        "| pit_type | n stops | min | median | p90 | What it means |",
        "|---|---|---|---|---|---|",
    ]
    for r in pr["rows"]:
        lines.append(
            f"| **{r['pit_type']}** | {_count(r['n_stops'])} | {r['min_s']:.1f} s | "
            f"**{r['median_s']:.1f} s** | {r['p90_s']:.1f} s | "
            f"{_REGIME_NOTES.get(r['pit_type'], '')} |"
        )
    return _wrap("pit-regimes", lines)


def render_simulator(b: dict[str, Any]) -> str:
    validate_simulator(b)
    s = b["all_races"]
    lines = [
        "Source: `docs/simulator_benchmark.json`, written by "
        f"`scripts/race_retrospective.py` on {str(b['generated_at_utc'])[:10]} "
        f"({_count(b['n_sim'])} simulations per race).",
        "",
        "Two baselines. *Lap-1 order*: every classified finisher finishes where they were "
        "after lap 1. *Pace order*: drivers finish in order of their race pace, ignoring "
        "strategy and track position. All three are scored on classified finishers only, "
        "re-ranked 1..n, as mean absolute error (MAE) in positions. Lower is better. The "
        "simulator gets hindsight on who finished, the strategies run and each driver's race "
        "pace, but not the result or the real Safety Car laps.",
        "",
        "| Race | Drivers | Simulator MAE | Lap-1 order MAE | Pace order MAE | "
        "Overtake threshold |",
        "|---|---|---|---|---|---|",
    ]
    for r in b["highlighted"]:
        best = min(r["sim_mae"], r["baseline_mae"], r["pace_rank_mae"])

        def cell(v: float, best: float = best) -> str:
            return f"**{v:.2f}**" if v == best else f"{v:.2f}"

        lines.append(
            f"| {r['year']} {r['race']} | {_count(r['n_drivers'])} | {cell(r['sim_mae'])} | "
            f"{cell(r['baseline_mae'])} | {cell(r['pace_rank_mae'])} | "
            f"{r['overtake_difficulty_s']:.1f} s |"
        )
    lines += [
        f"| **All {_count(s['n_races'])} races (mean)** | | **{s['sim_mae_mean']:.2f}** | "
        f"{s['baseline_mae_mean']:.2f} | {s['pace_rank_mae_mean']:.2f} | |",
        "",
        f"Across all {_count(s['n_races'])} races the simulator beats the lap-1 baseline in "
        f"{_count(s['n_sim_better'])}, loses in {_count(s['n_baseline_better'])} and ties in "
        f"{_count(s['n_tied'])}. It beats the pace-order baseline in "
        f"{_count(s['n_sim_better_than_pace_rank'])}.",
    ]
    if s["sim_mae_mean"] >= min(s["baseline_mae_mean"], s["pace_rank_mae_mean"]):
        lines.append(
            "On average the simulator does **not** beat the best baseline. Treat its "
            "finishing positions as a what-if tool, not a forecast."
        )
    return _wrap("simulator", lines, "docs/simulator_benchmark.json")


def replace_named_block(text: str, name: str, block: str) -> str:
    """Swap the generated block called name (markers inclusive) for block."""
    start, end = section_markers(name)
    start_prefix = start.split(" (generated")[0]
    if text.count(start_prefix) != 1 or text.count(end) != 1:
        raise MetricsError(f"text must contain each '{name}' marker exactly once")
    i = text.index(start_prefix)
    j = text.index(end) + len(end)
    if j < i:
        raise MetricsError(f"'{name}' end marker comes before the start marker")
    return text[:i] + block + text[j:]


# Files that carry the undercut table under the original START/END markers.
UNDERCUT_DOCS = ("README.md", "docs/model_cards/undercut_classifier.md")

# Which named generated blocks each file carries.
GENERATED_DOCS: dict[str, tuple[str, ...]] = {
    "README.md": ("degradation", "pit-cost", "pit-regimes", "simulator"),
    "docs/model_cards/undercut_classifier.md": (),
    "docs/model_cards/degradation_model.md": ("degradation",),
    "docs/methodology.md": ("degradation", "pit-cost", "pit-regimes"),
}


def render_named(name: str, metrics: dict[str, Any], simulator: dict[str, Any] | None) -> str:
    if name == "simulator":
        if simulator is None:
            raise MetricsError("docs/simulator_benchmark.json is missing")
        return render_simulator(simulator)
    renderers = {
        "degradation": render_degradation,
        "pit-cost": render_pit_cost,
        "pit-regimes": render_pit_regimes,
    }
    if name not in renderers:
        raise MetricsError(f"unknown generated block '{name}'")
    return renderers[name](metrics)


def render_document(
    rel_path: str, text: str, metrics: dict[str, Any], simulator: dict[str, Any] | None
) -> str:
    """Return text with every generated block of rel_path brought up to date."""
    if rel_path in UNDERCUT_DOCS:
        text = replace_block(text, render_block(metrics))
    for name in GENERATED_DOCS.get(rel_path, ()):
        text = replace_named_block(text, name, render_named(name, metrics, simulator))
    return text
