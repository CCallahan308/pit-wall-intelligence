"""Render docs/metrics.json and docs/simulator_benchmark.json into the
generated blocks of the README and the docs listed in GENERATED_DOCS.

uv run python scripts/render_readme_metrics.py          # rewrite stale files
uv run python scripts/render_readme_metrics.py --check  # exit 1 if any file is stale
"""

from __future__ import annotations

import argparse
import json
import sys

from pitwall.metrics_report import (
    GENERATED_DOCS,
    METRICS_PATH,
    PROJECT_ROOT,
    SIMULATOR_PATH,
    MetricsError,
    render_document,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail instead of writing")
    args = parser.parse_args(argv)

    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        simulator = (
            json.loads(SIMULATOR_PATH.read_text(encoding="utf-8"))
            if SIMULATOR_PATH.exists()
            else None
        )
        stale = []
        for rel_path in GENERATED_DOCS:
            path = PROJECT_ROOT / rel_path
            text = path.read_text(encoding="utf-8")
            updated = render_document(rel_path, text, metrics, simulator)
            if updated == text:
                continue
            stale.append(rel_path)
            if not args.check:
                path.write_text(updated, encoding="utf-8")
    except (OSError, json.JSONDecodeError, MetricsError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not stale:
        print("[OK] All generated metrics blocks are up to date.")
        return 0
    if args.check:
        print(
            f"[ERROR] Stale generated blocks in: {', '.join(stale)}; run `make readme-metrics`.",
            file=sys.stderr,
        )
        return 1
    print(f"[OK] Updated generated blocks in: {', '.join(stale)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
