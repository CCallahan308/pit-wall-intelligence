"""The undercut write-up must match the study JSON, and its placeholders must all resolve."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _renderer():
    spec = importlib.util.spec_from_file_location(
        "render_undercut_writeup", ROOT / "scripts" / "render_undercut_writeup.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rendered_writeup_is_current() -> None:
    mod = _renderer()
    data = json.loads(mod.DATA.read_text())
    assert mod.OUTPUT.read_text() == mod.render(mod.TEMPLATE.read_text(), data)


def test_render_fails_loudly_on_missing_path() -> None:
    mod = _renderer()
    with pytest.raises(KeyError):
        mod.render("{{pct:nope/missing}}", {"a": 1})


def test_render_formats() -> None:
    mod = _renderer()
    data = {"x": {"est": 0.5, "lo": 0.25, "hi": 0.75}, "n": {"est": 1234.0}}
    assert mod.render("{{pct:x}}", data) == "50%"
    assert mod.render("{{pci:x}}", data) == "50% (95% CI 25-75%)"
    assert mod.render("{{numci:x:2}}", data) == "0.50 (95% CI 0.25-0.75)"
    assert mod.render("{{int:n}}", data) == "1,234"


def test_monaco_writeup_is_current() -> None:
    mod = _renderer()
    data_path, template_path, output_path = mod.WRITEUPS["monaco_2024"]
    data = json.loads(data_path.read_text())
    assert output_path.read_text() == mod.render(template_path.read_text(), data)


def test_render_text_placeholder() -> None:
    mod = _renderer()
    assert mod.render("{{text:t}}", {"t": "| a |"}) == "| a |"
    with pytest.raises(TypeError):
        mod.render("{{text:n}}", {"n": 1})
