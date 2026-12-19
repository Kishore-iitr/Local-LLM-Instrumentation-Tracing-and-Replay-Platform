"""Replay diff page: side-by-side latency and outputs of a recorded vs. replayed session."""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(layout="wide", page_title="Replay diff")
st.title("Replay diff")

use_mock = st.sidebar.toggle("Show mock replays (results/mock/)", value=False)
rdir = ROOT / "results" / ("mock/replays" if use_mock else "replays")
files = sorted(rdir.glob("*.json")) if rdir.exists() else []
if not files:
    st.info(f"No replay diffs in {rdir}. Run scripts/replay.py <run.json> <config.yaml>.")
    st.stop()
if use_mock:
    st.warning("Mock replay: scripted timings from a fake model. Not results.")

pick = st.selectbox("diff", files, format_func=lambda p: p.stem.replace("__vs__", " → "))
d = json.loads(pick.read_text(encoding="utf-8"))

c1, c2, c3, c4 = st.columns(4)
c1.metric("requests", d["n_requests"])
c2.metric(f"total s ({d['source_config']})", f"{d['total_e2e_s_src']:.2f}")
c3.metric(f"total s ({d['target_config']})", f"{d['total_e2e_s_tgt']:.2f}",
          delta=f"{d['total_e2e_s_tgt'] - d['total_e2e_s_src']:+.2f}", delta_color="inverse")
c4.metric("identical outputs", f"{d['outputs_identical']}/{d['n_requests']}")

rows = pd.DataFrame(d["rows"])
long = rows.melt(id_vars=["id", "bucket"], value_vars=["e2e_ms_src", "e2e_ms_tgt"],
                 var_name="side", value_name="e2e ms")
long["side"] = long["side"].map({"e2e_ms_src": d["source_config"],
                                 "e2e_ms_tgt": d["target_config"]})
st.plotly_chart(px.bar(long, x="id", y="e2e ms", color="side", barmode="group",
                       title="End-to-end latency per request"), use_container_width=True)

only_diff = st.toggle("Only requests whose outputs differ", value=False)
view = rows[~rows.output_identical] if only_diff else rows
st.dataframe(view[["id", "bucket", "e2e_ms_src", "e2e_ms_tgt", "e2e_delta_ms",
                   "output_identical", "first_divergence_char"]],
             use_container_width=True, hide_index=True)

sel = st.selectbox("inspect request", view["id"].tolist()) if len(view) else None
if sel:
    r = rows[rows.id == sel].iloc[0]
    a, b = st.columns(2)
    a.markdown(f"**{d['source_config']}** · {r.e2e_ms_src:.0f} ms")
    a.code(r.output_src, language=None)
    b.markdown(f"**{d['target_config']}** · {r.e2e_ms_tgt:.0f} ms")
    b.code(r.output_tgt, language=None)
