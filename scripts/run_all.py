"""Run the full real benchmark in order, then the report. Takes a few hours on the laptop.

  uv run python scripts/run_all.py            # everything
  uv run python scripts/run_all.py --mock     # the same sequence with the mock backend

Order: GPU latency (Q4, Q8, F16) -> quality on GPU (Q4, Q8, F16) -> CPU latency
(Q4, Q8, F16) -> tracing overhead -> replays (gpu_q8 -> gpu_q4, gpu_q4 -> cpu_q4) -> report.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable]


def run(*args: str) -> None:
    print(">>", " ".join(args), flush=True)
    subprocess.run([*PY, *args], cwd=ROOT, check=True)


def latest_bench(name: str, mock: bool) -> Path:
    d = ROOT / "results" / ("mock/runs" if mock else "runs")
    return sorted(d.glob(f"{name}-bench-*.json"))[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="stages to skip: gpu quality cpu overhead replay report")
    a = ap.parse_args()
    m = ["--mock"] if a.mock else []
    gpu = [f"configs/gpu_{q}.yaml" for q in ("q4", "q8", "f16")]
    cpu = [f"configs/cpu_{q}.yaml" for q in ("q4", "q8", "f16")]
    if "gpu" not in a.skip:
        run("scripts/run_bench.py", *gpu, *m)
    if "quality" not in a.skip:
        run("scripts/run_quality.py", *gpu, *m)
    if "cpu" not in a.skip:
        run("scripts/run_bench.py", *cpu, *m)
    if "overhead" not in a.skip:
        run("scripts/run_overhead.py", "configs/overhead_cpu_q4.yaml", *m)
    if "replay" not in a.skip:
        run("scripts/replay.py", str(latest_bench("gpu_q8", a.mock)), "configs/gpu_q4.yaml", *m)
        run("scripts/replay.py", str(latest_bench("gpu_q4", a.mock)), "configs/cpu_q4.yaml", *m)
    if "report" not in a.skip and not a.mock:
        run("scripts/make_report.py")


if __name__ == "__main__":
    main()
