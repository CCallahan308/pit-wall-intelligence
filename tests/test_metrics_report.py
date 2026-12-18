"""Tests for the README metrics block and its source file, docs/metrics.json."""

from __future__ import annotations

import copy
import json

import pytest

from pitwall.metrics_report import (
    END_MARKER,
    GENERATED_DOCS,
    METRICS_PATH,
    PROJECT_ROOT,
    README_PATH,
    SIMULATOR_PATH,
    START_MARKER,
    MetricsError,
    render_block,
    render_degradation,
    render_document,
    render_pit_cost,
    render_pit_regimes,
    render_simulator,
    replace_block,
    replace_named_block,
    section_markers,
    validate_metrics,
    validate_simulator,
)


def _valid() -> dict:
    return {
        "schema_version": 2,
        "provenance": "rerun",
        "generated_at_utc": "2026-12-13T12:00:00Z",
        "dataset": {
            "seasons": [2023, 2024],
            "n_races": 40,
            "n_lap_rows": 50_000,
            "n_stints": 2_000,
            "n_pit_stops": 900,
            "n_circuits": 24,
        },
        "undercut": {
            "training_filter": "pit_type == 'GREEN'",
            "n_examples": 800,
            "base_rate": 0.1,
            "n_train": 600,
            "n_test": 200,
            "n_train_races": 30,
            "n_test_races": 10,
            "cv_auc_mean": 0.66,
            "cv_auc_std": 0.05,
            "models": [
                {"name": "constant (base rate)", "auc": 0.5, "brier": 0.09, "log_loss": 0.32},
                {"name": "threshold rule", "auc": 0.45, "brier": 0.24, "log_loss": 0.67},
                {"name": "LightGBM", "auc": 0.67, "brier": 0.08, "log_loss": 0.30},
            ],
        },
        "degradation": {
            "within_mae_s": 1.13,
            "n_test_laps_within": 12_000,
            "loco_median_mae_s": 10.2,
            "loco_iqr_s": [7.4, 13.2],
            "n_loco_circuits": 29,
            "loco_hardest": [{"circuit": "Belgian Grand Prix", "mae_s": 22.6}],
            "loco_easiest": [{"circuit": "Bahrain Grand Prix", "mae_s": 3.1}],
            "n_circuit_curves": 87,
            "n_compound_fallback_curves": 5,
        },
        "pit_cost": {
            "stop_filter": "pit_type == 'GREEN'",
            "n_circuits": 29,
            "fastest": [
                {
                    "circuit": "Australian Grand Prix",
                    "median_s": 16.2,
                    "ci95_low_s": 15.0,
                    "ci95_high_s": 17.0,
                    "n_stops": 30,
                }
            ],
            "slowest": [
                {
                    "circuit": "Singapore Grand Prix",
                    "median_s": 31.5,
                    "ci95_low_s": 30.0,
                    "ci95_high_s": 33.0,
                    "n_stops": 25,
                }
            ],
        },
        "pit_regimes": {
            "metric": "field_pit_loss_s",
            "rows": [
                {
                    "pit_type": "GREEN",
                    "n_stops": 1400,
                    "min_s": 2.0,
                    "median_s": 22.6,
                    "p90_s": 28.7,
                },
                {"pit_type": "SC", "n_stops": 200, "min_s": -9.6, "median_s": 19.3, "p90_s": 38.4},
            ],
        },
    }


def _sim() -> dict:
    return {
        "schema_version": 1,
        "generated_at_utc": "2026-12-18T00:00:00Z",
        "n_sim": 1000,
        "all_races": {
            "n_races": 67,
            "sim_mae_mean": 1.40,
            "baseline_mae_mean": 2.38,
            "pace_rank_mae_mean": 1.65,
            "n_sim_better": 61,
            "n_baseline_better": 6,
            "n_tied": 0,
            "n_sim_better_than_pace_rank": 47,
        },
        "highlighted": [
            {
                "year": 2024,
                "race": "Monaco Grand Prix",
                "n_drivers": 16,
                "sim_mae": 0.34,
                "baseline_mae": 0.5,
                "pace_rank_mae": 1.62,
                "overtake_difficulty_s": 2.5,
            }
        ],
    }


def test_committed_metrics_file_is_valid():
    validate_metrics(json.loads(METRICS_PATH.read_text(encoding="utf-8")))


def test_committed_simulator_file_is_valid():
    validate_simulator(json.loads(SIMULATOR_PATH.read_text(encoding="utf-8")))


@pytest.mark.parametrize("rel_path", sorted(GENERATED_DOCS))
def test_generated_blocks_match_json(rel_path):
    """The drift guard: every generated block must equal what the JSON renders to."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    simulator = json.loads(SIMULATOR_PATH.read_text(encoding="utf-8"))
    text = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
    assert render_document(rel_path, text, metrics, simulator) == text, (
        f"{rel_path} has stale generated blocks; run `make readme-metrics`"
    )


def test_readme_block_matches_metrics_file():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    assert replace_block(readme, render_block(metrics)) == readme


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        (("undercut", "base_rate"), None),
        (("undercut", "base_rate"), float("nan")),
        (("undercut", "base_rate"), 1.5),
        (("undercut", "base_rate"), "0.1"),
        (("undercut", "base_rate"), True),
        (("undercut", "cv_auc_std"), -0.01),
        (("undercut", "n_train"), -1),
        (("undercut", "n_train"), 1.5),
        (("dataset", "seasons"), []),
        (("provenance",), "guess"),
        (("schema_version",), 1),
        (("degradation", "loco_iqr_s"), [5.0, 1.0]),
        (("degradation", "within_mae_s"), -1.0),
        (("degradation", "loco_hardest"), []),
        (("pit_cost", "fastest"), [{"circuit": "X"}]),
        (
            ("pit_regimes", "rows"),
            [
                {
                    "pit_type": "SC",
                    "n_stops": 1,
                    "min_s": float("nan"),
                    "median_s": 1.0,
                    "p90_s": 2.0,
                }
            ],
        ),
    ],
)
def test_validate_rejects_invalid_values(path, bad):
    m = _valid()
    target = m
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(MetricsError):
        validate_metrics(m)


@pytest.mark.parametrize("field", ["auc", "brier", "log_loss", "name"])
def test_validate_rejects_missing_model_field(field):
    m = _valid()
    del m["undercut"]["models"][0][field]
    with pytest.raises(MetricsError, match=field):
        validate_metrics(m)


def test_validate_rejects_infinite_log_loss():
    m = _valid()
    m["undercut"]["models"][0]["log_loss"] = float("inf")
    with pytest.raises(MetricsError):
        validate_metrics(m)


def test_null_counts_render_as_na():
    m = _valid()
    m["undercut"]["n_train_races"] = None
    assert "n/a train races" in render_block(m)


def test_render_explains_auc_below_half_only_when_present():
    block = render_block(_valid())
    assert "worse than chance" in block
    assert "**threshold rule** has AUC 0.450" in block

    m = _valid()
    m["undercut"]["models"][1]["auc"] = 0.55
    assert "worse than chance" not in render_block(m)


def test_render_marks_best_models_and_formats():
    block = render_block(_valid())
    assert "| LightGBM | **0.670** | **0.0800** | 0.300 |" in block
    assert "base rate 10.0%" in block
    assert "0.660 ± 0.050" in block


def test_render_flags_transcribed_values():
    m = _valid()
    m["provenance"] = "transcribed"
    m["provenance_note"] = "from an old README"
    block = render_block(m)
    assert "Not yet re-run" in block
    assert "from an old README" in block
    assert "written by" not in block


def test_render_states_training_filter():
    m = _valid()
    m["undercut"]["training_filter"] = "none"
    assert "all stop types" in render_block(m)


def test_replace_block_requires_markers_once():
    block = render_block(_valid())
    with pytest.raises(MetricsError):
        replace_block("no markers here", block)
    twice = f"{START_MARKER}\n{END_MARKER}\n{START_MARKER}\n{END_MARKER}"
    with pytest.raises(MetricsError):
        replace_block(twice, block)
    reversed_markers = f"{END_MARKER}\n{START_MARKER}"
    with pytest.raises(MetricsError):
        replace_block(reversed_markers, block)


def test_replace_block_keeps_surrounding_text():
    readme = f"before\n{START_MARKER}\nSTALE-CONTENT\n{END_MARKER}\nafter"
    out = replace_block(readme, render_block(_valid()))
    assert out.startswith("before\n") and out.endswith("\nafter")
    assert "STALE-CONTENT" not in out


def test_validate_does_not_mutate():
    m = _valid()
    snapshot = copy.deepcopy(m)
    validate_metrics(m)
    assert m == snapshot


@pytest.mark.parametrize("section", ["degradation", "pit_cost", "pit_regimes"])
def test_validate_requires_v2_sections(section):
    m = _valid()
    del m[section]
    with pytest.raises(MetricsError, match=section):
        validate_metrics(m)


def test_render_sections():
    m = _valid()
    deg = render_degradation(m)
    assert "**1.13 s**" in deg and "IQR [7.40, 13.20]" in deg and "Belgian Grand Prix 22.6 s" in deg
    cost = render_pit_cost(m)
    assert "| Australian Grand Prix | 16.20 s | [15.00, 17.00] | 30 |" in cost
    regimes = render_pit_regimes(m)
    assert "| **SC** | 200 | -9.6 s | **19.3 s** | 38.4 s |" in regimes


def test_render_simulator_bolds_best_and_flags_losses():
    block = render_simulator(_sim())
    assert "| 2024 Monaco Grand Prix | 16 | **0.34** | 0.50 | 1.62 | 2.5 s |" in block
    assert "does **not** beat" not in block
    worse = _sim()
    worse["all_races"]["sim_mae_mean"] = 2.5
    assert "does **not** beat" in render_simulator(worse)


@pytest.mark.parametrize(
    ("key", "bad"),
    [("sim_mae_mean", -1.0), ("n_races", 1.5), ("pace_rank_mae_mean", None)],
)
def test_validate_simulator_rejects_bad_values(key, bad):
    b = _sim()
    b["all_races"][key] = bad
    with pytest.raises(MetricsError):
        validate_simulator(b)


def test_replace_named_block():
    start, end = section_markers("degradation")
    text = f"a\n{start}\nOLD\n{end}\nb"
    out = replace_named_block(text, "degradation", render_degradation(_valid()))
    assert "OLD" not in out and out.startswith("a\n") and out.endswith("\nb")
    with pytest.raises(MetricsError):
        replace_named_block("no markers", "degradation", "x")
