"""Benchmarks page: latency/throughput, quality and overhead from results/runs/."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llmbench.metrics import ecdf  # noqa: E402
from llmbench.report import latest, paired_vs_reference, quality_reference  # noqa: E402
from llmbench.runrecord import load_requests, load_runs  # noqa: E402

st.set_page_config(layout="wide", page_title="Benchmarks")
st.title("Benchmarks")

use_mock = st.sidebar.toggle("Show mock runs (results/mock/)", value=False)
runs_dir = ROOT / "results" / ("mock/runs" if use_mock else "runs")
runs = load_runs(runs_dir) if runs_dir.exists() else []
if use_mock:
    st.warning("Mock runs: scripted timings from a fake model. Not results.")
if not runs:
    st.info(f"No run files in {runs_dir}. Run scripts/run_bench.py first.")
    st.stop()

bench = latest(runs, "bench")
quality = latest(runs, "quality")


def mean(m: dict, k: str):
    return (m.get(k) or {}).get("mean")


def std(m: dict, k: str):
    return (m.get(k) or {}).get("std")


rows = []
for name, r in bench.items():
    c, m = r["config"], r.get("metrics", {})
    rows.append({
        "config": name, "quant": c["model"]["quant"], "device": c["backend"]["device"],
        "status": r["status"],
        "file MiB": (r.get("model_file") or {}).get("size_mib"),
        "prefill tok/s": mean(m, "prefill_tps_median"),
        "decode tok/s": mean(m, "decode_tps_median"),
        "decode tok/s std": std(m, "decode_tps_median"),
        "TTFT p50 ms": mean(m, "ttft_ms_p50"), "TTFT p95 ms": mean(m, "ttft_ms_p95"),
        "e2e p50 ms": mean(m, "e2e_ms_p50"), "e2e p95 ms": mean(m, "e2e_ms_p95"),
        "peak VRAM MiB": mean(m, "vram_peak_mib"), "peak RAM MiB": mean(m, "ram_peak_mib"),
        "run": r["run_id"],
    })
df = pd.DataFrame(rows).sort_values(["device", "quant"])
st.subheader("Latency and throughput (mean over repetitions)")
st.dataframe(df, use_container_width=True, hide_index=True)

ok = df[df.status == "ok"]
if not ok.empty:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(ok, x="config", y="decode tok/s", error_y="decode tok/s std",
                           color="device", title="Decode tokens/s"), use_container_width=True)
    cdf_rows = []
    for name in ok.config:
        lat = [x["e2e_ms"] for x in load_requests(bench[name]) if not x["warmup"] and x["ok"]]
        xs, ys = ecdf(lat)
        cdf_rows += [{"config": name, "e2e ms": a, "fraction": b}
                     for a, b in zip(xs, ys, strict=True)]
    c2.plotly_chart(px.line(pd.DataFrame(cdf_rows), x="e2e ms", y="fraction", color="config",
                            log_x=True, title="Latency CDF"), use_container_width=True)

st.subheader("Quality (ARC-Challenge)")
ref = quality_reference(quality)
qrows = []
for name, r in quality.items():
    if r["status"] != "ok":
        qrows.append({"config": name, "status": r["status"]})
        continue
    m = r["metrics"]
    d = paired_vs_reference(r, ref) if ref else None
    qrows.append({
        "config": name, "quant": r["config"]["model"]["quant"], "status": "ok",
        "accuracy %": 100 * m["accuracy"], "CI lo %": 100 * m["ci95_lo"],
        "CI hi %": 100 * m["ci95_hi"],
        "Δ vs ref pp": None if d is None else 100 * d["diff"],
        "Δ CI lo": None if d is None else 100 * d["ci_lo"],
        "Δ CI hi": None if d is None else 100 * d["ci_hi"],
    })
if qrows:
    if ref:
        st.caption(f"Paired differences vs. {ref['config']['name']} (highest precision that ran)")
    st.dataframe(pd.DataFrame(qrows), use_container_width=True, hide_index=True)
else:
    st.info("No quality runs.")

st.subheader("Tracing overhead")
overs = sorted((r for r in runs if r["task"] == "overhead"), key=lambda r: r["created_utc"])
if overs:
    o = overs[-1]
    st.dataframe(pd.DataFrame([
        {"mode": k, "compute ms": v["compute_ms_total"]["mean"],
         "decode tok/s": v["decode_tps"]["mean"],
         "overhead %": (v.get("overhead_pct") or {}).get("mean"),
         "overhead % std": (v.get("overhead_pct") or {}).get("std"),
         "events/request": v["events_per_request"]["mean"]}
        for k, v in o["metrics"]["modes"].items()]), use_container_width=True, hide_index=True)
else:
    st.info("No overhead run.")

with st.expander("Raw run JSON"):
    pick = st.selectbox("run", [r["run_id"] for r in runs])
    st.json(next(r for r in runs if r["run_id"] == pick))
