"""Render docs/writeups/undercut_label_study.md from its template and the study JSON.

Every number in the write-up is a placeholder filled from
docs/writeups/data/undercut_study.json, so the text cannot drift from the code.

    uv run python scripts/render_undercut_writeup.py          # write the .md
    uv run python scripts/render_undercut_writeup.py --check  # exit 1 if it is stale

Placeholders (path segments joined by '/'):
    {{pct:path}}      est as a whole percent             ->  69%
    {{pci:path}}      est with 95% CI in percent         ->  69% (58-79%)
    {{num:path:2}}    est with N decimals                ->  1.60
    {{numci:path:2}}  est with N decimals and 95% CI     ->  1.60 (1.01-2.08)
    {{int:path}}      integer
    {{text:path}}     a string from the JSON, inserted as is (pre-rendered markdown)

Write-ups (--writeup): undercut (default) and monaco_2024.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "writeups" / "data" / "undercut_study.json"
TEMPLATE = ROOT / "docs" / "writeups" / "undercut_label_study.template.md"
OUTPUT = ROOT / "docs" / "writeups" / "undercut_label_study.md"
WRITEUPS = {
    "undercut": (DATA, TEMPLATE, OUTPUT),
    "monaco_2024": (
        ROOT / "docs" / "writeups" / "data" / "monaco_2024.json",
        ROOT / "docs" / "writeups" / "2024_monaco_strategy.template.md",
        ROOT / "docs" / "writeups" / "2024_monaco_strategy.md",
    ),
}
_PLACEHOLDER = re.compile(r"\{\{(pct|pci|num|numci|int|text):([^}:]+)(?::(\d+))?\}\}")


def _lookup(data: dict, path: str) -> object:
    node: object = data
    for part in path.split("/"):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"path not found in study JSON: {path!r} (at {part!r})")
        node = node[part]
    return node


def _est(node: object, path: str) -> float:
    if isinstance(node, dict):
        node = node["est"]
    if not isinstance(node, (int, float)):
        raise TypeError(f"{path!r} is not a number")
    return float(node)


def render(template: str, data: dict) -> str:
    def sub(m: re.Match[str]) -> str:
        kind, path, dec = m.group(1), m.group(2), m.group(3)
        node = _lookup(data, path)
        if kind == "text":
            if not isinstance(node, str):
                raise TypeError(f"{path!r} is not a string")
            return node
        est = _est(node, path)
        d = int(dec) if dec else 2
        has_ci = isinstance(node, dict) and "lo" in node
        if kind == "int":
            return f"{round(est):,}"
        if kind == "pct":
            return f"{est * 100:.0f}%"
        if kind == "num":
            return f"{est:.{d}f}"
        if not has_ci:
            raise ValueError(f"{path!r} has no confidence interval")
        assert isinstance(node, dict)
        if kind == "pci":
            return f"{est * 100:.0f}% (95% CI {node['lo'] * 100:.0f}-{node['hi'] * 100:.0f}%)"
        return f"{est:.{d}f} (95% CI {node['lo']:.{d}f}-{node['hi']:.{d}f})"

    return _PLACEHOLDER.sub(sub, template)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--writeup", choices=sorted(WRITEUPS), default="undercut")
    args = parser.parse_args()
    data_path, template_path, output_path = WRITEUPS[args.writeup]
    data = json.loads(data_path.read_text())
    text = render(template_path.read_text(), data)
    if args.check:
        if not output_path.exists() or output_path.read_text() != text:
            print(
                f"{output_path.name} is stale; run "
                f"scripts/render_undercut_writeup.py --writeup {args.writeup}"
            )
            return 1
        return 0
    output_path.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
