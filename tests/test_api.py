"""Tests for the FastAPI inference service."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_predict_undercut_returns_probability():
    payload = {
        "gap_ahead_s": 1.8,
        "gap_behind_s": 2.5,
        "tyre_age": 18,
        "tyre_age_delta_vs_ahead": -4,
        "tyre_age_delta_vs_behind": 4,
        "compound_idx": 1,
        "current_deg_slope": 0.08,
        "expected_fresh_pace_delta": 1.4,
        "laps_remaining": 32,
        "race_progress_pct": 0.36,
        "sc_prob_next_5": 0.05,
        "pit_loss_circuit_s": 22.5,
        "track_evolution_s_per_lap": -0.02,
    }
    r = client.post("/predict_undercut", json=payload)
    if r.status_code == 503:
        pytest.skip("models not trained in this environment")
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["prob_gain"] <= 1.0
    assert body["inference_ms"] > 0
    assert "model_version" in body


def test_predict_undercut_rejects_bad_input():
    # tyre_age out of range
    payload = {
        "gap_ahead_s": 1.8,
        "gap_behind_s": 2.5,
        "tyre_age": 500,  # invalid
        "laps_remaining": 32,
        "race_progress_pct": 0.36,
    }
    r = client.post("/predict_undercut", json=payload)
    assert r.status_code == 422


def test_simulate_race_returns_distribution():
    payload = {
        "circuit": "Italian Grand Prix",
        "total_laps": 53,
        "sc_rate_per_race": 0.6,
        "pit_loss_s": 22.5,
        "n_sim": 100,
        "drivers": [
            {
                "code": "VER",
                "grid": 1,
                "base_pace_s": 82.5,
                "pit_laps": [22],
                "compounds": ["MEDIUM", "HARD"],
            },
            {
                "code": "HAM",
                "grid": 3,
                "base_pace_s": 82.7,
                "pit_laps": [18, 40],
                "compounds": ["SOFT", "MEDIUM", "HARD"],
            },
        ],
    }
    r = client.post("/simulate_race", json=payload)
    if r.status_code == 503:
        pytest.skip("models not trained in this environment")
    assert r.status_code == 200
    body = r.json()
    assert set(body["expected_finish"].keys()) == {"VER", "HAM"}
    # Probabilities should be in [0, 1]
    for _code, p in body["p_win"].items():
        assert 0.0 <= p <= 1.0


def test_simulate_race_rejects_mismatched_compounds():
    payload = {
        "circuit": "Italian Grand Prix",
        "total_laps": 53,
        "n_sim": 100,
        "drivers": [
            # 1 pit lap should have 2 compounds, this has 3 -> 422
            {
                "code": "VER",
                "grid": 1,
                "base_pace_s": 82.5,
                "pit_laps": [22],
                "compounds": ["MEDIUM", "HARD", "SOFT"],
            },
            {
                "code": "HAM",
                "grid": 2,
                "base_pace_s": 82.7,
                "pit_laps": [18, 40],
                "compounds": ["SOFT", "MEDIUM", "HARD"],
            },
        ],
    }
    r = client.post("/simulate_race", json=payload)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# Input bounds on /simulate_race (DoS guard) and base-rate handling
# ---------------------------------------------------------------------------


def _driver(code: str = "VER", **overrides):
    d = {
        "code": code,
        "grid": 1,
        "base_pace_s": 82.5,
        "pit_laps": [22],
        "compounds": ["MEDIUM", "HARD"],
    }
    d.update(overrides)
    return d


def _sim_payload(drivers=None, **overrides):
    p = {
        "circuit": "Italian Grand Prix",
        "total_laps": 53,
        "n_sim": 100,
        "drivers": drivers if drivers is not None else [_driver("VER"), _driver("HAM", grid=2)],
    }
    p.update(overrides)
    return p


@pytest.mark.parametrize(
    "payload",
    [
        # fewer than 2 / more than 22 drivers
        _sim_payload(drivers=[_driver("VER")]),
        _sim_payload(drivers=[_driver(f"D{i:02d}", grid=1 + i % 22) for i in range(23)]),
        # pit_laps: non-positive, over the lap ceiling, too many entries
        _sim_payload(drivers=[_driver("VER", pit_laps=[0]), _driver("HAM")]),
        _sim_payload(drivers=[_driver("VER", pit_laps=[81]), _driver("HAM")]),
        _sim_payload(
            drivers=[
                _driver("VER", pit_laps=[5, 10, 15, 20, 25, 30], compounds=["SOFT"] * 7),
                _driver("HAM"),
            ]
        ),
        # unknown compound
        _sim_payload(drivers=[_driver("VER", compounds=["MEDIUM", "PURPLE"]), _driver("HAM")]),
        # circuit length / emptiness
        _sim_payload(circuit="x" * 65),
        _sim_payload(circuit=""),
    ],
    ids=[
        "one-driver",
        "23-drivers",
        "pit-lap-zero",
        "pit-lap-81",
        "six-stops",
        "bad-compound",
        "long-circuit",
        "empty-circuit",
    ],
)
def test_simulate_race_rejects_unbounded_or_invalid_inputs(payload):
    r = client.post("/simulate_race", json=payload)
    assert r.status_code == 422


def test_simulate_race_rejects_pit_lap_at_or_after_finish():
    # 422 must win over the 503 "model not loaded" path.
    payload = _sim_payload(
        total_laps=53, drivers=[_driver("VER", pit_laps=[53]), _driver("HAM", grid=2)]
    )
    r = client.post("/simulate_race", json=payload)
    assert r.status_code == 422
    assert "total_laps" in r.json()["detail"]


def test_simulate_race_accepts_lowercase_compounds():
    payload = _sim_payload(
        drivers=[_driver("VER", compounds=["medium", "hard"]), _driver("HAM", grid=2)]
    )
    r = client.post("/simulate_race", json=payload)
    # 200 with a model, 503 without -- but never a validation error.
    assert r.status_code in (200, 503)


class _StubClassifier:
    """Minimal stand-in exposing what the endpoint touches."""

    model = object()

    def __init__(self, metrics: dict):
        self.metrics = metrics

    def predict_proba(self, X):
        return [0.2]


_UNDERCUT_PAYLOAD = {
    "gap_ahead_s": 1.8,
    "gap_behind_s": 2.5,
    "tyre_age": 18,
    "laps_remaining": 32,
    "race_progress_pct": 0.36,
}


def test_predict_undercut_reports_stored_base_rate(monkeypatch):
    import api.main as api_main

    monkeypatch.setattr(api_main, "_CLF", _StubClassifier({"base_rate": 0.096}))
    r = client.post("/predict_undercut", json=_UNDERCUT_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["base_rate"] == pytest.approx(0.096)


def test_predict_undercut_base_rate_is_null_when_artifact_has_none(monkeypatch):
    """No silent fallback to a hard-coded constant."""
    import api.main as api_main

    monkeypatch.setattr(api_main, "_CLF", _StubClassifier({}))
    r = client.post("/predict_undercut", json=_UNDERCUT_PAYLOAD)
    assert r.status_code == 200
    assert r.json()["base_rate"] is None
    assert r.json()["prob_gain"] == pytest.approx(0.2)
