"""Write results/summary.md, results/charts/*.png and results/resume_bullets.md.

Reads only results/runs/*.json (+ per-request JSONL) and results/replays/*.json.
Refuses mock runs.

  uv run python scripts/make_report.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _common  # noqa: F401

from llmbench.report import MockRunError, build_report
from llmbench.runrecord import RESULTS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=RESULTS)
    a = ap.parse_args()
    try:
        out = build_report(a.results, readme=RESULTS.parent / "README.md")
    except MockRunError as exc:
        sys.exit(f"refusing: {exc}")
    print("wrote", out["summary"], out["bullets"], *out["charts"], sep="\n  ")


if __name__ == "__main__":
    main()
