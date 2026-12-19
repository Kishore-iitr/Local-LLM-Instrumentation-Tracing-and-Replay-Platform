"""Latency/throughput benchmark for one config (3 fresh-server repetitions by default).

  uv run python scripts/run_bench.py configs/gpu_q4.yaml
  uv run python scripts/run_bench.py configs/gpu_q4.yaml --mock      # no GPU, results/mock/
"""

from __future__ import annotations

import argparse
import json

import _common  # noqa: F401

from llmbench.bench import run_bench
from llmbench.runrecord import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--mock", action="store_true", help="scripted fake model; writes results/mock/")
    ap.add_argument("--repetitions", type=int, help="override protocol.repetitions")
    ap.add_argument("--limit", type=int, help="only the first N prompts (smoke test)")
    a = ap.parse_args()
    for path in a.configs:
        cfg = load_config(path)
        if a.repetitions:
            cfg["protocol"]["repetitions"] = a.repetitions
        if a.limit:
            cfg["inputs"]["limit"] = a.limit
        out = run_bench(cfg, mock=a.mock)
        rec = json.loads(out.read_text(encoding="utf-8"))
        m = rec.get("metrics", {})
        dec = m.get("decode_tps_median", {}).get("mean")
        print(f"{cfg['name']}: status={rec['status']} decode_tps_median(mean over reps)={dec} "
              f"-> {out}")


if __name__ == "__main__":
    main()
