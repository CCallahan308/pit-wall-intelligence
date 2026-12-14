"""Single source of truth for the undercut-model numbers quoted in the README.

`scripts/train_and_validate.py` writes `docs/metrics.json`.
`scripts/render_readme_metrics.py` renders it into the README between the
markers below. `tests/test_metrics_report.py` fails if the README block and
the JSON file disagree, so the two cannot drift apart.

Number formats in the rendered table:
  AUC        3 decimals
  Brier      4 decimals
  log loss   3 decimals
  base rate  percent, 1 decimal
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "docs" / "metrics.json"
README_PATH = PROJECT_ROOT / "README.md"

START_MARKER = "<!-- metrics:start (generated from docs/metrics.json; do not edit by hand) -->"
END_MARKER = "<!-- metrics:end -->"

SCHEMA_VERSION = 1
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
    return m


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
        "Source: [`docs/metrics.json`](docs/metrics.json)"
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
