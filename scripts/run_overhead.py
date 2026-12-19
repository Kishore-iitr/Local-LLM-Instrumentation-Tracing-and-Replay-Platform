"""Telemetry overhead: C++ tracer with --trace off / timing / full on the same prompts.

  uv run python scripts/run_overhead.py configs/overhead_cpu_q4.yaml
"""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401

from llmbench.overhead import run_overhead
from llmbench.runrecord import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--repetitions", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.repetitions:
        cfg["overhead"]["repetitions"] = a.repetitions
    out = run_overhead(cfg, mock=a.mock)
    rec = json.loads(out.read_text(encoding="utf-8"))
    for mode, m in rec["metrics"]["modes"].items():
        print(mode, {k: v.get("mean") for k, v in m.items()})
    print("->", out)


if __name__ == "__main__":
    main()
