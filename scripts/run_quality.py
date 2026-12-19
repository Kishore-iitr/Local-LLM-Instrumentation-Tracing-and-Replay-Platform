"""ARC-Challenge (200 pinned items) accuracy for one or more configs.

  uv run python scripts/run_quality.py configs/gpu_q4.yaml configs/gpu_q8.yaml configs/cpu_f16.yaml
"""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401

from llmbench.bench import run_quality
from llmbench.runrecord import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N items (smoke test)")
    a = ap.parse_args()
    for path in a.configs:
        cfg = load_config(path)
        if a.limit:
            cfg["quality"]["limit"] = a.limit
        out = run_quality(cfg, mock=a.mock)
        rec = json.loads(out.read_text(encoding="utf-8"))
        print(f"{cfg['name']}: status={rec['status']} metrics={rec.get('metrics')} -> {out}")


if __name__ == "__main__":
    main()
