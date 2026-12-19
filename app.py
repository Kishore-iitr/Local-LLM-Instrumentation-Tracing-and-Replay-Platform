"""Live telemetry page: runs the C++ tracer on one prompt and visualises its event stream.

Paths come from environment variables (or the repo defaults):
  LLMBENCH_TELEMETRY_EXE  default build/telemetry/bin/Release/llama-telemetry.exe
  LLMBENCH_MODEL          default models/qwen2.5-1.5b-instruct-q4_k_m.gguf
Other pages (sidebar): Benchmarks, Replay diff.
"""

import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from llmbench.events import parse_line  # noqa: E402

DEFAULT_EXE = os.environ.get(
    "LLMBENCH_TELEMETRY_EXE", str(ROOT / "build/telemetry/bin/Release/llama-telemetry.exe"))
DEFAULT_MODEL = os.environ.get(
    "LLMBENCH_MODEL", str(ROOT / "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"))

st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# ---------- Session state ----------
if "latency_events" not in st.session_state:
    st.session_state.latency_events = []
if "anomalies" not in st.session_state:
    st.session_state.anomalies = []
if "attention_events" not in st.session_state:
    st.session_state.attention_events = {}    # layer_id -> event
if "stats_events" not in st.session_state:
    st.session_state.stats_events = {}        # layer_id -> event
if "generated_text" not in st.session_state:
    st.session_state.generated_text = ""
if "selected_layer" not in st.session_state:
    st.session_state.selected_layer = 0
if "console_logs" not in st.session_state:
    st.session_state.console_logs = []
if "process" not in st.session_state:
    st.session_state.process = None
if "reader_thread" not in st.session_state:
    st.session_state.reader_thread = None
if "capture_done" not in st.session_state:
    st.session_state.capture_done = False
if "step" not in st.session_state:
    st.session_state.step = 0
if "run_summary" not in st.session_state:
    st.session_state.run_summary = None
if "line_queue" not in st.session_state:
    st.session_state.line_queue = queue.Queue()

# ---------- Background reader ----------
def reader_thread_func(process, q):
    try:
        for line in iter(process.stdout.readline, ''):
            clean = line.strip()
            if clean:
                q.put(clean)
        process.stdout.close()
        process.wait()
    except Exception:
        pass
    finally:
        q.put(None)

def process_line(clean):
    """Parse a JSON line from the C++ telemetry and update session state."""
    event = parse_line(clean)
    if event is None:
        return
    etype = event.get("type")
    if etype == "latency":
        st.session_state.latency_events.append({
            "layer_id": event["layer_id"],
            "type": event["layer_type"],
            "latency_ms": event["latency_ms"],
            "device": event.get("device", "CPU")
        })
    elif etype == "stats":
        st.session_state.stats_events[event["layer_id"]] = event
    elif etype == "anomaly":
        st.session_state.anomalies.append({
            "Timestamp": time.strftime("%H:%M:%S"),
            "Layer": event.get("layer_id", "N/A"),
            "Severity": event.get("severity", "?"),
            "Issue": event.get("issue", "")
        })
    elif etype == "attention_matrix":
        st.session_state.attention_events[event["layer_id"]] = event
    elif etype == "generation":
        st.session_state.generated_text = event.get("text", "")
    elif etype == "summary":
        st.session_state.run_summary = event

def rebuild_state(up_to_step):
    """Replay logged lines up to the given step to reconstruct state."""
    st.session_state.latency_events.clear()
    st.session_state.anomalies.clear()
    st.session_state.attention_events.clear()
    st.session_state.stats_events.clear()
    st.session_state.generated_text = ""
    for i in range(min(up_to_step, len(st.session_state.console_logs))):
        process_line(st.session_state.console_logs[i])

# ---------- Visualization helpers ----------
def build_topology():
    layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events
                     if ev["layer_id"] != -1})
    if not layers:
        return "Awaiting layer data..."
    tree = ["▼ model", "  ► embed_tokens", "  ▼ layers"]
    for lid in layers:
        marker = "●" if lid == st.session_state.selected_layer else "►"
        tree.append(f"   {marker} layers.{lid}")
    return "\n".join(tree)

def create_flow_chart(events):
    if not events:
        return None
    layers = defaultdict(list)
    for ev in events:
        layers[ev["layer_id"]].append(ev)
    sorted_layers = sorted(layers.items())
    fig = go.Figure()
    for lid, sub_events in sorted_layers:
        for ev in sub_events:
            fig.add_trace(go.Bar(
                name=f"Layer {lid} {ev['type']}",
                x=[ev["latency_ms"]],
                y=[f"Layer {lid}"],
                orientation='h',
                marker_color='#636EFA' if ev['type'] == 'Attn' else '#EF553B',
                text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
                textposition='inside',
                showlegend=False
            ))
    fig.update_layout(
        barmode='stack',
        title="Per‑Layer Latency Breakdown",
        xaxis_title="Latency (ms)",
        height=max(600, 100 + 25 * len(sorted_layers)),
        margin=dict(l=120, r=20, t=40, b=40)
    )
    return fig

def show_attention(placeholder):
    sel = st.session_state.selected_layer
    if sel in st.session_state.attention_events:
        ev = st.session_state.attention_events[sel]
        matrix = np.array(ev["matrix"])
        n_rows, n_cols = matrix.shape

        tokens = ev.get("tokens", [])
        # Pad or truncate tokens to match matrix dimensions
        if len(tokens) < n_rows:
            tokens += [f"T{i}" for i in range(len(tokens), n_rows)]
        elif len(tokens) > n_rows:
            tokens = tokens[:n_rows]

        # For x-axis (keys) we need exactly n_cols tokens
        x_tokens = (tokens[:n_cols] if len(tokens) >= n_cols
                    else tokens + [f"T{i}" for i in range(len(tokens), n_cols)])

        fig = px.imshow(
            matrix,
            x=x_tokens,
            y=tokens[:n_rows],
            labels=dict(x="Key Tokens", y="Query Tokens", color="Attention Weight"),
            title=f"Layer {sel} | Attention Matrix (Head {ev.get('head_id', 0)})",
            color_continuous_scale="Viridis",
            height=500,
            aspect="auto"
        )
        fig.update_xaxes(side="top")
        placeholder.plotly_chart(fig, use_container_width=True)
    else:
        available = sorted(st.session_state.attention_events.keys())
        msg = f"No attention data for layer {sel}."
        if available:
            msg += f" Available layers: {', '.join(map(str, available))}."
        placeholder.info(msg)

def show_metrics(placeholder):
    sel = st.session_state.selected_layer
    if sel in st.session_state.stats_events:
        ev = st.session_state.stats_events[sel]
        layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == sel]
        lat_fig = None
        if layer_lat:
            df = pd.DataFrame(layer_lat)
            lat_fig = px.bar(
                df, x="type", y="latency_ms", color="type",
                title=f"Layer {sel} Sub‑module Latency",
                color_discrete_map={"Attn": "#636EFA", "MLP": "#EF553B"},
                height=250
            )
        with placeholder.container():
            st.json(ev)
            if lat_fig:
                st.plotly_chart(lat_fig, use_container_width=True)
    else:
        placeholder.info(f"No tensor stats for layer {sel}.")

# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚙️ Engine Controls")
    prompt = st.text_area(
        "Prompt",
        placeholder="Type your query here...",
        value="Why is the sky blue?",
        height=120
    )
    model_path = st.text_input("GGUF Model Path", value=DEFAULT_MODEL)
    exe_path = st.text_input("Telemetry executable", value=DEFAULT_EXE)
    n_predict = st.number_input("Tokens to generate", min_value=1, max_value=256, value=12)
    trace_mode = st.selectbox("Trace mode", ["full", "timing", "off"], index=0,
                              help="full: latency + tensor stats + attention; timing: latency "
                                   "only; off: no callback (summary event only)")
    st.markdown("---")

    if st.button("🚀 Start Capture", use_container_width=True, type="primary"):
        # Reset state
        st.session_state.latency_events.clear()
        st.session_state.anomalies.clear()
        st.session_state.attention_events.clear()
        st.session_state.stats_events.clear()
        st.session_state.generated_text = ""
        st.session_state.console_logs.clear()
        st.session_state.capture_done = False
        st.session_state.step = 0
        st.session_state.run_summary = None

        cmd = [exe_path, "-m", model_path, "-p", prompt, "-n", str(int(n_predict)),
               "--trace", trace_mode]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            st.session_state.process = proc
            q = queue.Queue()
            st.session_state.line_queue = q
            thread = threading.Thread(target=reader_thread_func, args=(proc, q), daemon=True)
            st.session_state.reader_thread = thread
            thread.start()
        except FileNotFoundError:
            st.error("Telemetry executable not found. Check the path.")

    st.markdown("---")
    st.subheader("Attention Layer Selector")
    available_layers = sorted(st.session_state.attention_events.keys())
    if available_layers:
        selected = st.select_slider(
            "Select Layer",
            options=available_layers,
            value=(st.session_state.selected_layer
                   if st.session_state.selected_layer in available_layers
                   else available_layers[0])
        )
        if st.button("🔄 Load Attention", use_container_width=True):
            st.session_state.selected_layer = selected
    else:
        st.info("No attention data captured yet. Run inference first.")

    # Keep original layer number input for compatibility with other panels
    # (but we'll use the selected_layer from the slider)
    st.session_state.selected_layer = st.number_input(
        "Layer ID (fallback)",
        min_value=0,
        max_value=99,
        value=st.session_state.selected_layer,
        step=1,
        help="Manually set layer if slider is not available"
    )

    total_steps = len(st.session_state.console_logs)
    if total_steps > 0:
        st.markdown("---")
        st.subheader("Step Navigation")
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn1:
            if st.button("−", help="Previous step"):
                if st.session_state.step > 0:
                    st.session_state.step -= 1
        with col_btn3:
            if st.button("+", help="Next step"):
                if st.session_state.step < total_steps:
                    st.session_state.step += 1
        st.session_state.step = st.slider(
            "Step",
            min_value=0,
            max_value=total_steps,
            value=st.session_state.step,
            step=1,
            disabled=not st.session_state.capture_done,
            help="Only enabled after capture finishes."
        )

# ---------- Main layout ----------
st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

col_top1, col_top2 = st.columns([1, 1.5])
with col_top1:
    st.markdown("### 1. MODEL TOPOLOGY")
    topo_placeholder = st.empty()
with col_top2:
    st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
    packet_placeholder = st.empty()

st.markdown("---")
st.markdown("### 📝 Model Output")
output_placeholder = st.empty()
st.markdown("---")

st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
flow_placeholder = st.empty()
st.markdown("---")

st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
attn_placeholder = st.empty()
st.markdown("---")

col_bot1, col_bot2 = st.columns([1, 1])
with col_bot1:
    st.markdown("### 5. RUNTIME METRICS INSPECTOR")
    metrics_placeholder = st.empty()
with col_bot2:
    st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
    anomaly_placeholder = st.empty()

if st.session_state.console_logs:
    st.download_button(
        "⬇️ Download full log",
        "\n".join(st.session_state.console_logs),
        file_name="telemetry_full.jsonl",
        mime="text/plain"
    )

# ---------- Process incoming lines ----------
if st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
    while not st.session_state.line_queue.empty():
        line = st.session_state.line_queue.get_nowait()
        if line is None:
            st.session_state.capture_done = True
            st.session_state.process = None
            break
        st.session_state.console_logs.append(line)
        process_line(line)
    st.session_state.step = len(st.session_state.console_logs)
else:
    if st.session_state.process and st.session_state.process.poll() is not None:
        st.session_state.capture_done = True
        st.session_state.process = None

if st.session_state.console_logs and st.session_state.capture_done:
    rebuild_state(st.session_state.step)

# ---------- Update visualizations ----------
topo_placeholder.code(build_topology(), language="text")
log_text = "\n".join(st.session_state.console_logs[-200:])
packet_placeholder.text_area("Full JSON stream", value=log_text, height=300, disabled=True)

if st.session_state.capture_done:
    flow_fig = create_flow_chart(st.session_state.latency_events)
    if flow_fig:
        flow_placeholder.plotly_chart(flow_fig, use_container_width=True)
    if st.session_state.run_summary:
        s = st.session_state.run_summary
        st.caption(f"trace={s['trace']} · prompt tokens {s['n_prompt']} · generated "
                   f"{s['n_gen']} · prefill {s['prefill_ms']:.1f} ms · decode "
                   f"{s['decode_ms']:.1f} ms")
    else:
        flow_placeholder.info("No latency data yet.")

    show_attention(attn_placeholder)
    show_metrics(metrics_placeholder)

    if st.session_state.anomalies:
        anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies),
                                      use_container_width=True)
    else:
        anomaly_placeholder.info("No anomalies detected.")

    if st.session_state.generated_text:
        output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
    else:
        output_placeholder.info(
            "Model output will appear after inference (generation event).")
else:
    flow_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    attn_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    metrics_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    anomaly_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    output_placeholder.info(
        "Running inference... Model output will appear once execution is complete.")

if (not st.session_state.capture_done and st.session_state.reader_thread
        and st.session_state.reader_thread.is_alive()):
    time.sleep(0.2)
    st.rerun()
