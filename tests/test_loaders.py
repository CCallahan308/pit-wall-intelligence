"""Model loaders: missing file is quiet, a broken artifact is logged."""

from __future__ import annotations

import logging

import pytest

from pitwall.models.loaders import load_degradation_model, load_undercut_classifier

LOADERS = [load_degradation_model, load_undercut_classifier]


@pytest.mark.parametrize("loader", LOADERS)
def test_missing_artifact_returns_none_without_error_log(loader, tmp_path, caplog):
    with caplog.at_level(logging.ERROR):
        assert loader(tmp_path / "nope.joblib") is None
    assert not caplog.records


@pytest.mark.parametrize("loader", LOADERS)
def test_corrupt_artifact_returns_none_and_logs_exception(loader, tmp_path, caplog):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a joblib file")
    with caplog.at_level(logging.ERROR, logger="pitwall.models.loaders"):
        assert loader(bad) is None
    assert len(caplog.records) == 1
    assert "bad.joblib" in caplog.records[0].getMessage()
    assert caplog.records[0].exc_info is not None
