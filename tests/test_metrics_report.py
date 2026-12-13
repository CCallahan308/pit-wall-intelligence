"""Tests for the README metrics block and its source file, docs/metrics.json."""

from __future__ import annotations

import copy
import json

import pytest

from pitwall.metrics_report import (
    END_MARKER,
    METRICS_PATH,
    README_PATH,
    START_MARKER,
    MetricsError,
    render_block,
    replace_block,
    validate_metrics,
)


def _valid() -> dict:
    return {
        "schema_version": 1,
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
    }


def test_committed_metrics_file_is_valid():
    validate_metrics(json.loads(METRICS_PATH.read_text(encoding="utf-8")))


def test_readme_block_matches_metrics_file():
    """The drift guard: README numbers must equal what docs/metrics.json renders to."""
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    assert replace_block(readme, render_block(metrics)) == readme, (
        "README metrics block is stale; run `make readme-metrics`"
    )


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
        (("schema_version",), 2),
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
