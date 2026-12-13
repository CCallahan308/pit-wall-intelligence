"""Render docs/metrics.json into the README's generated metrics block.

uv run python scripts/render_readme_metrics.py          # rewrite README.md if stale
uv run python scripts/render_readme_metrics.py --check  # exit 1 if README.md is stale
"""

from __future__ import annotations

import argparse
import json
import sys

from pitwall.metrics_report import (
    METRICS_PATH,
    README_PATH,
    MetricsError,
    render_block,
    replace_block,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail instead of writing")
    args = parser.parse_args(argv)

    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        readme = README_PATH.read_text(encoding="utf-8")
        updated = replace_block(readme, render_block(metrics))
    except (OSError, json.JSONDecodeError, MetricsError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if updated == readme:
        print("[OK] README metrics block is up to date.")
        return 0
    if args.check:
        print("[ERROR] README metrics block is stale; run `make readme-metrics`.", file=sys.stderr)
        return 1
    README_PATH.write_text(updated, encoding="utf-8")
    print(f"[OK] Updated the metrics block in {README_PATH.name} from {METRICS_PATH.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
