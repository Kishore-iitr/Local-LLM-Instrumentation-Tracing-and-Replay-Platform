"""Replay a recorded run's requests against another config and diff them.

  uv run python scripts/replay.py results/runs/gpu_q8-....json configs/gpu_q4.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _common  # noqa: F401

from llmbench.replay import replay
from llmbench.runrecord import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source_run", help="run JSON whose per-request trace is replayed")
    ap.add_argument("target_config")
    ap.add_argument("--rep", type=int, default=1, help="which recorded repetition to replay")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    src_path = Path(a.source_run)
    src = json.loads(src_path.read_text(encoding="utf-8"))
    src["_path"] = str(src_path)
    run_path, diff_path = replay(src, load_config(a.target_config), mock=a.mock, rep=a.rep)
    d = json.loads(diff_path.read_text(encoding="utf-8"))
    print(f"total {d['total_e2e_s_src']:.2f}s -> {d['total_e2e_s_tgt']:.2f}s, identical outputs "
          f"{d['outputs_identical']}/{d['n_requests']}")
    print("run:", run_path, "\ndiff:", diff_path, "and", diff_path.with_suffix(".md"))


if __name__ == "__main__":
    main()
