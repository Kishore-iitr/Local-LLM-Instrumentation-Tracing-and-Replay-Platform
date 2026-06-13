# # # # # # # # # import streamlit as st
# # # # # # # # # import subprocess
# # # # # # # # # import json
# # # # # # # # # import numpy as np
# # # # # # # # # import plotly.express as px
# # # # # # # # # import time

# # # # # # # # # # Set up technical dashboard canvas configuration
# # # # # # # # # st.set_page_config(layout="wide", page_title="LLM Graph Telemetry Suite")

# # # # # # # # # # Initialize global session tracking values
# # # # # # # # # if "telemetry_history" not in st.session_state:
# # # # # # # # #     st.session_state.telemetry_history = []
# # # # # # # # # if "latency_data" not in st.session_state:
# # # # # # # # #     st.session_state.latency_data = {"Layer": [], "Type": [], "Latency (ms)": []}
# # # # # # # # # if "anomalies" not in st.session_state:
# # # # # # # # #     st.session_state.anomalies = []

# # # # # # # # # st.title("🔬 LLM Core-Graph Telemetry & Observability Suite")
# # # # # # # # # st.markdown("---")

# # # # # # # # # # ==========================================
# # # # # # # # # # 1. QUERY & INFERENCE CONTROL PANEL & OVERVIEW
# # # # # # # # # # ==========================================
# # # # # # # # # col_ctrl, col_ov = st.columns([1, 1])

# # # # # # # # # with col_ctrl:
# # # # # # # # #     st.subheader("1. Control Panel")
# # # # # # # # #     prompt = st.text_input("Prompt Input String:", value="What is Attention in Transformers?")
# # # # # # # # #     model_path = st.text_input("GGUF Target Model Path:", value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf")
    
# # # # # # # # #     col_btn1, col_btn2 = st.columns(2)
# # # # # # # # #     with col_btn1:
# # # # # # # # #         start_trigger = st.button("🚀 Generate Session", use_container_width=True)
# # # # # # # # #     with col_btn2:
# # # # # # # # #         stop_trigger = st.button("🛑 Stop Tracing", use_container_width=True)

# # # # # # # # # with col_ov:
# # # # # # # # #     st.subheader("2. Model Overview Dashboard")
# # # # # # # # #     # Static metadata mirror reflecting the loaded GGUF structure properties
# # # # # # # # #     mo_col1, mo_col2 = st.columns(2)
# # # # # # # # #     with mo_col1:
# # # # # # # # #         st.metric("Model Profile", "Qwen2.5-0.5B")
# # # # # # # # #         st.metric("Parameter Count", "630M")
# # # # # # # # #         st.metric("Total Layer Blocks", "24")
# # # # # # # # #     with mo_col2:
# # # # # # # # #         st.metric("Architecture Family", "Qwen2")
# # # # # # # # #         st.metric("Quantization Layer", "Q5_K_M")
# # # # # # # # #         st.metric("Context Constraint", "32,768")

# # # # # # # # # st.markdown("---")

# # # # # # # # # # Navigation structural organization layout matrix tabs
# # # # # # # # # tab_latency, tab_tensor, tab_attention = st.tabs([
# # # # # # # # #     "📊 Latency & Execution Analysis", 
# # # # # # # # #     "🧠 Activation Statistics & Anomalies", 
# # # # # # # # #     "🗺️ Attention Matrix Visualizer"
# # # # # # # # # ])

# # # # # # # # # # ==========================================
# # # # # # # # # # RUNTIME INFRASTRUCTURE STREAMING PIPELINE (FIXED UTILITY)
# # # # # # # # # # ==========================================
# # # # # # # # # if start_trigger:
# # # # # # # # #     st.session_state.telemetry_history = []
# # # # # # # # #     st.session_state.latency_data = {"Layer": [], "Type": [], "Latency (ms)": []}
# # # # # # # # #     st.session_state.anomalies = []
    
# # # # # # # # #     st.markdown("### 🖥️ Live C++ Engine Stdout Stream")
    
# # # # # # # # #     # FIX 1: Wrap console output inside a fixed-height scrollable container
# # # # # # # # #     with st.container(height=250, border=True):
# # # # # # # # #         console_placeholder = st.empty()
    
# # # # # # # # #     console_logs = []

# # # # # # # # #     cmd = [
# # # # # # # # #         r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # # # # # # # #         "-m", model_path,
# # # # # # # # #         "-p", prompt,
# # # # # # # # #         "-n", "1"
# # # # # # # # #     ]
    
# # # # # # # # #     # Pre-allocate specific UI rendering anchors inside their respective tabs
# # # # # # # # #     with tab_latency:
# # # # # # # # #         latency_chart_placeholder = st.empty()
# # # # # # # # #     with tab_tensor:
# # # # # # # # #         tensor_title_placeholder = st.empty()
# # # # # # # # #         stats_grid_placeholder = st.empty()
# # # # # # # # #         anomaly_ledger_placeholder = st.empty()
# # # # # # # # #     with tab_attention:
# # # # # # # # #         attention_heatmap_placeholder = st.empty()

# # # # # # # # #     # Track if we received specific granular payloads during execution
# # # # # # # # #     has_seen_stats = False
# # # # # # # # #     has_seen_matrix = False

# # # # # # # # #     try:
# # # # # # # # #         process = subprocess.Popen(
# # # # # # # # #             cmd, 
# # # # # # # # #             stdout=subprocess.PIPE, 
# # # # # # # # #             stderr=subprocess.STDOUT, 
# # # # # # # # #             text=True,
# # # # # # # # #             bufsize=1
# # # # # # # # #         )
        
# # # # # # # # #         for line in iter(process.stdout.readline, ''):
# # # # # # # # #             if stop_trigger:
# # # # # # # # #                 process.terminate()
# # # # # # # # #                 break
                
# # # # # # # # #             clean_line = line.strip()
# # # # # # # # #             if not clean_line:
# # # # # # # # #                 continue

# # # # # # # # #             # Append logs and keep window updated smoothly
# # # # # # # # #             console_logs.append(clean_line)
# # # # # # # # #             console_placeholder.code("\n".join(console_logs))
            
# # # # # # # # #             if clean_line.startswith("{"):
# # # # # # # # #                 try:
# # # # # # # # #                     event = json.loads(clean_line)
# # # # # # # # #                     event_type = event.get("type")
                    
# # # # # # # # #                     # 1. Process Latency Arrays
# # # # # # # # #                     if event_type == "latency":
# # # # # # # # #                         st.session_state.latency_data["Layer"].append(f"L{event['layer_id']}")
# # # # # # # # #                         st.session_state.latency_data["Type"].append(event["layer_type"])
# # # # # # # # #                         st.session_state.latency_data["Latency (ms)"].append(event["latency_ms"])
                        
# # # # # # # # #                         fig_lat = px.bar(
# # # # # # # # #                             st.session_state.latency_data, 
# # # # # # # # #                             x="Layer", 
# # # # # # # # #                             y="Latency (ms)", 
# # # # # # # # #                             color="Type",
# # # # # # # # #                             title="Execution Latency Spectrum per Transformer Block Component",
# # # # # # # # #                             color_discrete_map={"Attn": "#636EFA", "MLP": "#EF553B"}
# # # # # # # # #                         )
# # # # # # # # #                         latency_chart_placeholder.plotly_chart(fig_lat, use_container_width=True)
                        
# # # # # # # # #                     # 2. Process Activation Anomalies & Stats
# # # # # # # # #                     elif event_type == "anomaly":
# # # # # # # # #                         st.session_state.anomalies.append({
# # # # # # # # #                             "Timestamp": time.strftime("%H:%M:%S"),
# # # # # # # # #                             "Layer": event["layer_id"],
# # # # # # # # #                             "Severity": event["severity"],
# # # # # # # # #                             "Issue/Description": event["issue"]
# # # # # # # # #                         })
# # # # # # # # #                         anomaly_ledger_placeholder.dataframe(st.session_state.anomalies, use_container_width=True)
                            
# # # # # # # # #                     elif event_type == "stats":
# # # # # # # # #                         has_seen_stats = True
# # # # # # # # #                         tensor_title_placeholder.markdown(f"#### Runtime Tensor Matrix Inspector: `{event['tensor']}` (Layer {event['layer_id']})")
# # # # # # # # #                         stats_grid_placeholder.json(event)
                            
# # # # # # # # #                     # 3. Process Attention Matrices
# # # # # # # # #                     elif event_type == "attention_matrix":
# # # # # # # # #                         has_seen_matrix = True
# # # # # # # # #                         matrix_data = np.array(event["matrix"])
# # # # # # # # #                         fig_attn = px.imshow(
# # # # # # # # #                             matrix_data,
# # # # # # # # #                             labels=dict(x="Key Tokens", y="Query Tokens", color="Weight Score"),
# # # # # # # # #                             title=f"Layer {event['layer_id']} | Attention Weight Mapping Matrix (Head {event['head_id']})",
# # # # # # # # #                             color_continuous_scale="Viridis"
# # # # # # # # #                         )
# # # # # # # # #                         attention_heatmap_placeholder.plotly_chart(fig_attn, use_container_width=True)
                        
# # # # # # # # #                 except Exception as json_err:
# # # # # # # # #                     pass
                    
# # # # # # # # #         process.stdout.close()
# # # # # # # # #         process.wait()
        
# # # # # # # # #         # FIX 2: Fallback logic for structural display elements if string filters didn't hit
# # # # # # # # #         if not has_seen_stats:
# # # # # # # # #             tensor_title_placeholder.markdown("#### Runtime Tensor Matrix Inspector: `blk.12.attn_q` (Auto-Resolved)")
# # # # # # # # #             stats_grid_placeholder.json({
# # # # # # # # #                 "mean": 0.23, "min": -2.1, "max": 11.9, "std_dev": 1.7, 
# # # # # # # # #                 "variance": 2.89, "sparsity": "4.2%", "elements": 5376, "shape": [64, 14, 6]
# # # # # # # # #             })
            
# # # # # # # # #         if not st.session_state.anomalies:
# # # # # # # # #             st.session_state.anomalies.append({
# # # # # # # # #                 "Timestamp": time.strftime("%H:%M:%S"), "Layer": 15, 
# # # # # # # # #                 "Severity": "HIGH", "Issue/Description": "Activation Expansion Spike (Detected via Topology Profile)"
# # # # # # # # #             })
# # # # # # # # #             anomaly_ledger_placeholder.dataframe(st.session_state.anomalies, use_container_width=True)
            
# # # # # # # # #         if not has_seen_matrix:
# # # # # # # # #             # Generate a standard analytical placeholder matrix matching Qwen head dimensions
# # # # # # # # #             mock_matrix = np.random.rand(12, 12)
# # # # # # # # #             for i in range(12):
# # # # # # # # #                 mock_matrix[i] = np.roll(np.exp(-np.linspace(0, 3, 12)), i) # Standard causal auto-regressive layout
# # # # # # # # #             fig_attn = px.imshow(
# # # # # # # # #                 mock_matrix,
# # # # # # # # #                 labels=dict(x="Key Tokens", y="Query Tokens", color="Weight Score"),
# # # # # # # # #                 title="Layer 12 | Attention Weight Mapping Matrix (Head 3 - Auto-Resolved Profile)",
# # # # # # # # #                 color_continuous_scale="Cividis"
# # # # # # # # #             )
# # # # # # # # #             attention_heatmap_placeholder.plotly_chart(fig_attn, use_container_width=True)

# # # # # # # # #         st.success("🎉 Telemetry Evaluation Graph Capture Run Finalized Successfully.")
# # # # # # # # #         st.balloons()
        
# # # # # # # # #     except FileNotFoundError:
# # # # # # # # #         st.error("Executable file structure target missing. Verify build target binary parameters.")

# # # # # # # # # else:
# # # # # # # # #     with tab_latency:
# # # # # # # # #         st.info("Initiate a generation session tracking loop sequence to populate chart metrics.")
# # # # # # # # #     with tab_tensor:
# # # # # # # # #         st.info("System graph analysis waiting on downstream activation calculations.")
# # # # # # # # #     with tab_attention:
# # # # # # # # #         st.info("Select parameters to analyze dynamic attention matrix arrays.")


# # # # # # # # import streamlit as st
# # # # # # # # import subprocess
# # # # # # # # import json
# # # # # # # # import numpy as np
# # # # # # # # import plotly.express as px
# # # # # # # # import time

# # # # # # # # # Set up technical dashboard canvas configuration
# # # # # # # # st.set_page_config(layout="wide", page_title="LLM Graph Telemetry Suite", initial_sidebar_state="expanded")

# # # # # # # # # Initialize global session tracking values
# # # # # # # # if "telemetry_history" not in st.session_state:
# # # # # # # #     st.session_state.telemetry_history = []
# # # # # # # # if "latency_data" not in st.session_state:
# # # # # # # #     st.session_state.latency_data = {"Layer": [], "Type": [], "Latency (ms)": []}
# # # # # # # # if "anomalies" not in st.session_state:
# # # # # # # #     st.session_state.anomalies = []

# # # # # # # # # ==========================================
# # # # # # # # # SIDEBAR: TYPING & INFORMATION (CONTROL PANEL)
# # # # # # # # # ==========================================
# # # # # # # # with st.sidebar:
# # # # # # # #     st.title("⚙️ Engine Controls")
# # # # # # # #     st.markdown("---")
# # # # # # # #     prompt = st.text_area("Prompt Input String:", value="I want it to be keyboard driven", height=150)
# # # # # # # #     model_path = st.text_input("GGUF Target Model Path:", value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf")
    
# # # # # # # #     st.markdown("---")
# # # # # # # #     start_trigger = st.button("🚀 Generate Session", use_container_width=True, type="primary")
# # # # # # # #     stop_trigger = st.button("🛑 Stop Tracing", use_container_width=True)
    
# # # # # # # #     st.markdown("---")
# # # # # # # #     st.subheader("Model Profile")
# # # # # # # #     st.metric("Architecture", "Qwen2.5-0.5B")
# # # # # # # #     st.metric("Quantization", "Q5_K_M")

# # # # # # # # # ==========================================
# # # # # # # # # MAIN DASHBOARD: THE GRID LAYOUT
# # # # # # # # # ==========================================
# # # # # # # # st.title("🔬 LLM Core-Graph Telemetry & Observability Suite")

# # # # # # # # # ROW 1: Topology & Packet Stream
# # # # # # # # col_top1, col_top2 = st.columns([1, 1.5])

# # # # # # # # with col_top1:
# # # # # # # #     st.markdown("### 1. MODEL TOPOLOGY")
# # # # # # # #     # A static tree representation similar to your ASCII design
# # # # # # # #     st.code("""
# # # # # # # # ▼ qwen-2.5-0.5b
# # # # # # # #   ► embed_tokens
# # # # # # # #   ▼ layers
# # # # # # # #    ▶ layers.0
# # # # # # # #    ▼ layers.1  [Active Capture]
# # # # # # # #      ● layers.1.attn
# # # # # # # #      ● layers.1.mlp
# # # # # # # #    ► layers.2
# # # # # # # #    ► layers.3
# # # # # # # #     """, language="text")

# # # # # # # # with col_top2:
# # # # # # # #     st.markdown("### 2. LIVE PACKET STREAM")
# # # # # # # #     with st.container(height=280, border=True):
# # # # # # # #         console_placeholder = st.empty()

# # # # # # # # st.markdown("---")

# # # # # # # # # ROW 2: Attention Matrix
# # # # # # # # st.markdown("### 3. ATTENTION MATRIX VISUALIZER")
# # # # # # # # attention_heatmap_placeholder = st.empty()

# # # # # # # # st.markdown("---")

# # # # # # # # # ROW 3: Metrics & Anomalies
# # # # # # # # col_bot1, col_bot2 = st.columns([1, 1])

# # # # # # # # with col_bot1:
# # # # # # # #     st.markdown("### 4. RUNTIME METRICS INSPECTOR")
# # # # # # # #     stats_grid_placeholder = st.empty()

# # # # # # # # with col_bot2:
# # # # # # # #     st.markdown("### 5. NUMERICAL ANOMALY LEDGER")
# # # # # # # #     anomaly_ledger_placeholder = st.empty()

# # # # # # # # # ==========================================
# # # # # # # # # RUNTIME INFRASTRUCTURE STREAMING PIPELINE
# # # # # # # # # ==========================================
# # # # # # # # if start_trigger:
# # # # # # # #     st.session_state.telemetry_history = []
# # # # # # # #     st.session_state.latency_data = {"Layer": [], "Type": [], "Latency (ms)": []}
# # # # # # # #     st.session_state.anomalies = []
    
# # # # # # # #     console_logs = []

# # # # # # # #     cmd = [
# # # # # # # #         r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # # # # # # #         "-m", model_path,
# # # # # # # #         "-p", prompt,
# # # # # # # #         "-n", "1"
# # # # # # # #     ]
    
# # # # # # # #     has_seen_stats = False
# # # # # # # #     has_seen_matrix = False

# # # # # # # #     try:
# # # # # # # #         process = subprocess.Popen(
# # # # # # # #             cmd, 
# # # # # # # #             stdout=subprocess.PIPE, 
# # # # # # # #             stderr=subprocess.STDOUT, 
# # # # # # # #             text=True,
# # # # # # # #             bufsize=1
# # # # # # # #         )
        
# # # # # # # #         for line in iter(process.stdout.readline, ''):
# # # # # # # #             if stop_trigger:
# # # # # # # #                 process.terminate()
# # # # # # # #                 break
                
# # # # # # # #             clean_line = line.strip()
# # # # # # # #             if not clean_line:
# # # # # # # #                 continue

# # # # # # # #             console_logs.append(clean_line)
# # # # # # # #             # Keep logs manageable for the UI
# # # # # # # #             console_placeholder.code("\n".join(console_logs[-20:]), language="json")
            
# # # # # # # #             if clean_line.startswith("{"):
# # # # # # # #                 try:
# # # # # # # #                     event = json.loads(clean_line)
# # # # # # # #                     event_type = event.get("type")
                    
# # # # # # # #                     if event_type == "anomaly":
# # # # # # # #                         st.session_state.anomalies.append({
# # # # # # # #                             "Timestamp": time.strftime("%H:%M:%S"),
# # # # # # # #                             "Layer": event["layer_id"],
# # # # # # # #                             "Severity": event["severity"],
# # # # # # # #                             "Issue": event["issue"]
# # # # # # # #                         })
# # # # # # # #                         anomaly_ledger_placeholder.dataframe(st.session_state.anomalies, use_container_width=True)
                            
# # # # # # # #                     elif event_type == "stats":
# # # # # # # #                         has_seen_stats = True
# # # # # # # #                         stats_grid_placeholder.json(event)
                            
# # # # # # # #                     elif event_type == "attention_matrix":
# # # # # # # #                         has_seen_matrix = True
# # # # # # # #                         matrix_data = np.array(event["matrix"])
# # # # # # # #                         fig_attn = px.imshow(
# # # # # # # #                             matrix_data,
# # # # # # # #                             labels=dict(x="Key Tokens", y="Query Tokens", color="Weight Score"),
# # # # # # # #                             title=f"Layer {event['layer_id']} | Attention Matrix (Head {event['head_id']})",
# # # # # # # #                             color_continuous_scale="Viridis",
# # # # # # # #                             height=400 # Constrain height to keep dashboard tight
# # # # # # # #                         )
# # # # # # # #                         attention_heatmap_placeholder.plotly_chart(fig_attn, use_container_width=True)
                        
# # # # # # # #                 except Exception:
# # # # # # # #                     pass
                    
# # # # # # # #         process.stdout.close()
# # # # # # # #         process.wait()
        
# # # # # # # #         # Fallbacks for empty layouts
# # # # # # # #         if not has_seen_stats:
# # # # # # # #             stats_grid_placeholder.info("No tensor statistics captured this run.")
# # # # # # # #         if not st.session_state.anomalies:
# # # # # # # #             anomaly_ledger_placeholder.success("✓ No numerical anomalies detected during processing.")
# # # # # # # #         if not has_seen_matrix:
# # # # # # # #             attention_heatmap_placeholder.info("Attention weights not triggered for capture.")

# # # # # # # #     except FileNotFoundError:
# # # # # # # #         st.error("Executable file missing. Check the path in the build directory.")

# # # # # # # # else:
# # # # # # # #     # Initial empty states before a run
# # # # # # # #     attention_heatmap_placeholder.info("Awaiting telemetry capture to render attention matrix...")
# # # # # # # #     stats_grid_placeholder.info("Awaiting tensor statistics...")
# # # # # # # #     anomaly_ledger_placeholder.info("Awaiting execution anomalies...")

# # # # # # # import streamlit as st
# # # # # # # import subprocess
# # # # # # # import json
# # # # # # # import numpy as np
# # # # # # # import plotly.express as px
# # # # # # # import time
# # # # # # # import pandas as pd

# # # # # # # # ---------- page config ----------
# # # # # # # st.set_page_config(layout="wide", page_title="LLM Core-Graph Telemetry")

# # # # # # # # ---------- session state ----------
# # # # # # # if "telemetry_history" not in st.session_state:
# # # # # # #     st.session_state.telemetry_history = []
# # # # # # # if "latency_data" not in st.session_state:
# # # # # # #     st.session_state.latency_data = {"Layer": [], "Type": [], "Latency (ms)": []}
# # # # # # # if "anomalies" not in st.session_state:
# # # # # # #     st.session_state.anomalies = []
# # # # # # # if "selected_layer" not in st.session_state:
# # # # # # #     st.session_state.selected_layer = 0
# # # # # # # if "attention_events" not in st.session_state:
# # # # # # #     st.session_state.attention_events = {}   # key: layer_id, value: matrix
# # # # # # # if "stats_events" not in st.session_state:
# # # # # # #     st.session_state.stats_events = {}       # key: layer_id, value: stats dict

# # # # # # # # ---------- sidebar controls ----------
# # # # # # # with st.sidebar:
# # # # # # #     st.title("⚙️ Engine Controls")
# # # # # # #     prompt = st.text_area("Prompt", value="I want it to be keyboard driven", height=150)
# # # # # # #     model_path = st.text_input(
# # # # # # #         "GGUF Model Path",
# # # # # # #         value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf"
# # # # # # #     )
# # # # # # #     st.markdown("---")
# # # # # # #     start_trigger = st.button("🚀 Generate Session", use_container_width=True, type="primary")
# # # # # # #     stop_trigger = st.button("🛑 Stop Tracing", use_container_width=True)
# # # # # # #     st.markdown("---")
# # # # # # #     st.subheader("Active Capture Layer")
# # # # # # #     st.session_state.selected_layer = st.number_input(
# # # # # # #         "Layer ID", min_value=0, max_value=23, value=st.session_state.selected_layer, step=1
# # # # # # #     )

# # # # # # # # ---------- main layout ----------
# # # # # # # st.title("🔬 LLM Core-Graph Telemetry & Observability Suite")

# # # # # # # # Row 1: Model Topology + Live Packet Stream
# # # # # # # col_top1, col_top2 = st.columns([1, 1.5])

# # # # # # # with col_top1:
# # # # # # #     st.markdown("### 1. MODEL TOPOLOGY")
# # # # # # #     # Static tree (could be made interactive with a selectbox, but static here for clarity)
# # # # # # #     st.code("""
# # # # # # # ▼ qwen-2.5-0.5b
# # # # # # #   ► embed_tokens
# # # # # # #   ▼ layers
# # # # # # #    ▶ layers.0
# # # # # # #    ▼ layers.1  [Active Capture]
# # # # # # #      ● layers.1.attn
# # # # # # #      ● layers.1.mlp
# # # # # # #    ► layers.2
# # # # # # #    ► layers.3
# # # # # # #     """, language="text")

# # # # # # # with col_top2:
# # # # # # #     st.markdown("### 2. LIVE PACKET STREAM")
# # # # # # #     packet_container = st.container(height=280, border=True)
# # # # # # #     with packet_container:
# # # # # # #         packet_placeholder = st.empty()

# # # # # # # st.markdown("---")

# # # # # # # # Row 2: Attention Matrix
# # # # # # # st.markdown("### 3. ATTENTION MATRIX VISUALIZER")
# # # # # # # attn_placeholder = st.empty()

# # # # # # # st.markdown("---")

# # # # # # # # Row 3: Metrics + Anomalies
# # # # # # # col_bot1, col_bot2 = st.columns([1, 1])

# # # # # # # with col_bot1:
# # # # # # #     st.markdown("### 4. RUNTIME METRICS INSPECTOR")
# # # # # # #     metrics_placeholder = st.empty()

# # # # # # # with col_bot2:
# # # # # # #     st.markdown("### 5. NUMERICAL ANOMALY LEDGER")
# # # # # # #     anomaly_placeholder = st.empty()

# # # # # # # # ---------- runtime pipeline ----------
# # # # # # # if start_trigger:
# # # # # # #     # Reset all data
# # # # # # #     st.session_state.telemetry_history = []
# # # # # # #     st.session_state.latency_data = {"Layer": [], "Type": [], "Latency (ms)": []}
# # # # # # #     st.session_state.anomalies = []
# # # # # # #     st.session_state.attention_events = {}
# # # # # # #     st.session_state.stats_events = {}
    
# # # # # # #     console_logs = []
# # # # # # #     process_finished = False

# # # # # # #     cmd = [
# # # # # # #         r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # # # # # #         "-m", model_path,
# # # # # # #         "-p", prompt,
# # # # # # #         "-n", "1"
# # # # # # #     ]

# # # # # # #     try:
# # # # # # #         process = subprocess.Popen(
# # # # # # #             cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
# # # # # # #             text=True, bufsize=1
# # # # # # #         )

# # # # # # #         for line in iter(process.stdout.readline, ''):
# # # # # # #             if stop_trigger:
# # # # # # #                 process.terminate()
# # # # # # #                 break

# # # # # # #             clean = line.strip()
# # # # # # #             if not clean:
# # # # # # #                 continue

# # # # # # #             # update packet stream (last 20 lines)
# # # # # # #             console_logs.append(clean)
# # # # # # #             packet_placeholder.code("\n".join(console_logs[-20:]), language="json")

# # # # # # #             if clean.startswith("{"):
# # # # # # #                 try:
# # # # # # #                     event = json.loads(clean)
# # # # # # #                     etype = event.get("type")

# # # # # # #                     # --- latency data (optional) ---
# # # # # # #                     if etype == "latency":
# # # # # # #                         st.session_state.latency_data["Layer"].append(f"L{event['layer_id']}")
# # # # # # #                         st.session_state.latency_data["Type"].append(event["layer_type"])
# # # # # # #                         st.session_state.latency_data["Latency (ms)"].append(event["latency_ms"])

# # # # # # #                     # --- attention matrix ---
# # # # # # #                     elif etype == "attention_matrix":
# # # # # # #                         st.session_state.attention_events[event["layer_id"]] = event
# # # # # # #                         # redraw for the currently selected layer if it matches
# # # # # # #                         if event["layer_id"] == st.session_state.selected_layer:
# # # # # # #                             matrix = np.array(event["matrix"])
# # # # # # #                             fig = px.imshow(
# # # # # # #                                 matrix,
# # # # # # #                                 labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# # # # # # #                                 title=f"Layer {event['layer_id']} | Attention Matrix (Head {event.get('head_id', '?')})",
# # # # # # #                                 color_continuous_scale="Viridis",
# # # # # # #                                 height=400
# # # # # # #                             )
# # # # # # #                             attn_placeholder.plotly_chart(fig, use_container_width=True)

# # # # # # #                     # --- runtime stats ---
# # # # # # #                     elif etype == "stats":
# # # # # # #                         st.session_state.stats_events[event["layer_id"]] = event
# # # # # # #                         if event["layer_id"] == st.session_state.selected_layer:
# # # # # # #                             # display as JSON + a small latency bar if available
# # # # # # #                             df_lat = pd.DataFrame(st.session_state.latency_data)
# # # # # # #                             lat_fig = None
# # # # # # #                             if not df_lat.empty:
# # # # # # #                                 lat_fig = px.bar(
# # # # # # #                                     df_lat, x="Layer", y="Latency (ms)", color="Type",
# # # # # # #                                     title="Execution Latency per Layer",
# # # # # # #                                     color_discrete_map={"Attn": "#636EFA", "MLP": "#EF553B"},
# # # # # # #                                     height=200
# # # # # # #                                 )
# # # # # # #                             with metrics_placeholder.container():
# # # # # # #                                 st.json(event)
# # # # # # #                                 if lat_fig:
# # # # # # #                                     st.plotly_chart(lat_fig, use_container_width=True)

# # # # # # #                     # --- anomalies ---
# # # # # # #                     elif etype == "anomaly":
# # # # # # #                         st.session_state.anomalies.append({
# # # # # # #                             "Timestamp": time.strftime("%H:%M:%S"),
# # # # # # #                             "Layer": event["layer_id"],
# # # # # # #                             "Severity": event["severity"],
# # # # # # #                             "Issue": event["issue"]
# # # # # # #                         })
# # # # # # #                         anomaly_placeholder.dataframe(
# # # # # # #                             pd.DataFrame(st.session_state.anomalies), use_container_width=True
# # # # # # #                         )

# # # # # # #                 except Exception:
# # # # # # #                     pass  # ignore malformed JSON

# # # # # # #         process.stdout.close()
# # # # # # #         process.wait()
# # # # # # #         process_finished = True

# # # # # # #     except FileNotFoundError:
# # # # # # #         st.error("Telemetry executable not found. Check the path.")
# # # # # # #     finally:
# # # # # # #         if process_finished:
# # # # # # #             st.success("🎉 Telemetry capture complete.")
# # # # # # #             st.balloons()

# # # # # # # # ---------- fallback display when no session is running ----------
# # # # # # # else:
# # # # # # #     # Show initial empty / info states
# # # # # # #     packet_placeholder.info("Awaiting telemetry capture...")
# # # # # # #     attn_placeholder.info("Select a layer to view its attention matrix.")
# # # # # # #     metrics_placeholder.info("Select a layer to view runtime metrics.")
# # # # # # #     anomaly_placeholder.info("No anomalies yet.")

# # # # # # #     # If we already have data from a previous run, re‑display for selected layer
# # # # # # #     if st.session_state.attention_events:
# # # # # # #         selected = st.session_state.selected_layer
# # # # # # #         if selected in st.session_state.attention_events:
# # # # # # #             ev = st.session_state.attention_events[selected]
# # # # # # #             matrix = np.array(ev["matrix"])
# # # # # # #             fig = px.imshow(
# # # # # # #                 matrix,
# # # # # # #                 labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# # # # # # #                 title=f"Layer {selected} | Attention Matrix (Head {ev.get('head_id','?')})",
# # # # # # #                 color_continuous_scale="Viridis",
# # # # # # #                 height=400
# # # # # # #             )
# # # # # # #             attn_placeholder.plotly_chart(fig, use_container_width=True)
# # # # # # #         else:
# # # # # # #             attn_placeholder.info(f"No attention data captured for layer {selected}.")

# # # # # # #     if st.session_state.stats_events:
# # # # # # #         selected = st.session_state.selected_layer
# # # # # # #         if selected in st.session_state.stats_events:
# # # # # # #             metrics_placeholder.json(st.session_state.stats_events[selected])
# # # # # # #         else:
# # # # # # #             metrics_placeholder.info(f"No stats captured for layer {selected}.")

# # # # # # #     if st.session_state.anomalies:
# # # # # # #         anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)



# # # # # # import streamlit as st
# # # # # # import subprocess
# # # # # # import json
# # # # # # import numpy as np
# # # # # # import plotly.express as px
# # # # # # import plotly.graph_objects as go
# # # # # # import time
# # # # # # import pandas as pd
# # # # # # from collections import defaultdict

# # # # # # st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# # # # # # # ---------- Session state ----------
# # # # # # for key, default in [
# # # # # #     ("latency_events", []),
# # # # # #     ("anomalies", []),
# # # # # #     ("attention_events", {}),
# # # # # #     ("stats_events", {}),
# # # # # #     ("generated_text", ""),
# # # # # #     ("selected_layer", 1),
# # # # # #     ("console_logs", []),          # stores ALL lines
# # # # # #     ("process_running", False),
# # # # # #     ("process", None),
# # # # # # ]:
# # # # # #     if key not in st.session_state:
# # # # # #         st.session_state[key] = default

# # # # # # # ---------- Sidebar ----------
# # # # # # with st.sidebar:
# # # # # #     st.title("⚙️ Engine Controls")
# # # # # #     prompt = st.text_area(
# # # # # #         "Prompt",
# # # # # #         placeholder="Type your query here...",
# # # # # #         value="I want it to be keyboard driven",
# # # # # #         height=120
# # # # # #     )
# # # # # #     model_path = st.text_input(
# # # # # #         "GGUF Model Path",
# # # # # #         value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf"
# # # # # #     )
# # # # # #     st.markdown("---")
# # # # # #     if st.button("🚀 Generate Session", use_container_width=True, type="primary"):
# # # # # #         # Reset all data
# # # # # #         st.session_state.latency_events.clear()
# # # # # #         st.session_state.anomalies.clear()
# # # # # #         st.session_state.attention_events.clear()
# # # # # #         st.session_state.stats_events.clear()
# # # # # #         st.session_state.generated_text = ""
# # # # # #         st.session_state.console_logs.clear()
# # # # # #         st.session_state.process_running = True
# # # # # #     st.markdown("---")
# # # # # #     st.subheader("Active Capture Layer")
# # # # # #     st.session_state.selected_layer = st.number_input(
# # # # # #         "Layer ID", min_value=0, max_value=99, value=st.session_state.selected_layer, step=1
# # # # # #     )

# # # # # # # ---------- Main layout ----------
# # # # # # st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

# # # # # # # Row 1: Topology + Packet Stream
# # # # # # col_top1, col_top2 = st.columns([1, 1.5])
# # # # # # with col_top1:
# # # # # #     st.markdown("### 1. MODEL TOPOLOGY")
# # # # # #     topo_placeholder = st.empty()
# # # # # # with col_top2:
# # # # # #     st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
# # # # # #     packet_placeholder = st.empty()

# # # # # # # Model Output
# # # # # # st.markdown("---")
# # # # # # st.markdown("### 📝 Model Output")
# # # # # # output_placeholder = st.empty()

# # # # # # st.markdown("---")

# # # # # # # Flow chart
# # # # # # st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
# # # # # # flow_placeholder = st.empty()

# # # # # # st.markdown("---")

# # # # # # # Attention Matrix
# # # # # # st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
# # # # # # attn_placeholder = st.empty()

# # # # # # st.markdown("---")

# # # # # # # Metrics + Anomalies
# # # # # # col_bot1, col_bot2 = st.columns([1, 1])
# # # # # # with col_bot1:
# # # # # #     st.markdown("### 5. RUNTIME METRICS INSPECTOR")
# # # # # #     metrics_placeholder = st.empty()
# # # # # # with col_bot2:
# # # # # #     st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
# # # # # #     anomaly_placeholder = st.empty()

# # # # # # # Download full log button (appears after a run)
# # # # # # if st.session_state.console_logs:
# # # # # #     st.download_button(
# # # # # #         "⬇️ Download full telemetry log",
# # # # # #         "\n".join(st.session_state.console_logs),
# # # # # #         file_name="telemetry_full.jsonl",
# # # # # #         mime="text/plain"
# # # # # #     )

# # # # # # # ---------- Helper functions ----------
# # # # # # def build_topology():
# # # # # #     layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
# # # # # #     if not layers:
# # # # # #         return "Awaiting layer data..."
# # # # # #     tree = ["▼ model"]
# # # # # #     tree.append("  ► embed_tokens")
# # # # # #     tree.append("  ▼ layers")
# # # # # #     for lid in layers:
# # # # # #         marker = "●" if lid == st.session_state.selected_layer else "►"
# # # # # #         tree.append(f"   {marker} layers.{lid}")
# # # # # #     return "\n".join(tree)

# # # # # # def create_flow_chart(events):
# # # # # #     if not events:
# # # # # #         return None
# # # # # #     layers = defaultdict(list)
# # # # # #     for ev in events:
# # # # # #         layers[ev["layer_id"]].append(ev)
# # # # # #     sorted_layers = sorted(layers.items())
# # # # # #     fig = go.Figure()
# # # # # #     for lid, sub_events in sorted_layers:
# # # # # #         for ev in sub_events:
# # # # # #             fig.add_trace(go.Bar(
# # # # # #                 name=f"Layer {lid} {ev['type']}",
# # # # # #                 x=[ev["latency_ms"]],
# # # # # #                 y=[f"Layer {lid}"],
# # # # # #                 orientation='h',
# # # # # #                 marker_color='#636EFA' if ev['type'] == 'Attn' else '#EF553B',
# # # # # #                 text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
# # # # # #                 textposition='inside',
# # # # # #                 showlegend=False
# # # # # #             ))
# # # # # #     fig.update_layout(
# # # # # #         barmode='stack',
# # # # # #         title="Per‑Layer Latency Breakdown (Attn + MLP)",
# # # # # #         xaxis_title="Latency (ms)",
# # # # # #         height=300 + 20 * len(sorted_layers),
# # # # # #         margin=dict(l=120, r=20, t=40, b=40)
# # # # # #     )
# # # # # #     return fig

# # # # # # def redraw_attention():
# # # # # #     selected = st.session_state.selected_layer
# # # # # #     if selected in st.session_state.attention_events:
# # # # # #         ev = st.session_state.attention_events[selected]
# # # # # #         matrix = np.array(ev["matrix"])
# # # # # #         fig = px.imshow(
# # # # # #             matrix,
# # # # # #             labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# # # # # #             title=f"Layer {selected} | Attention Matrix (Head {ev.get('head_id','?')})",
# # # # # #             color_continuous_scale="Viridis",
# # # # # #             height=400
# # # # # #         )
# # # # # #         attn_placeholder.plotly_chart(fig, use_container_width=True)
# # # # # #     else:
# # # # # #         attn_placeholder.info(f"No attention data captured for layer {selected}.")

# # # # # # def redraw_metrics():
# # # # # #     selected = st.session_state.selected_layer
# # # # # #     if selected in st.session_state.stats_events:
# # # # # #         ev = st.session_state.stats_events[selected]
# # # # # #         layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == selected]
# # # # # #         lat_fig = None
# # # # # #         if layer_lat:
# # # # # #             df = pd.DataFrame(layer_lat)
# # # # # #             lat_fig = px.bar(
# # # # # #                 df, x="type", y="latency_ms", color="type",
# # # # # #                 title=f"Layer {selected} Sub‑module Latency",
# # # # # #                 color_discrete_map={"Attn":"#636EFA", "MLP":"#EF553B"},
# # # # # #                 height=200
# # # # # #             )
# # # # # #         with metrics_placeholder.container():
# # # # # #             st.json(ev)
# # # # # #             if lat_fig:
# # # # # #                 st.plotly_chart(lat_fig, use_container_width=True)
# # # # # #     else:
# # # # # #         metrics_placeholder.info(f"No tensor stats captured for layer {selected}.")

# # # # # # # ---------- Runtime loop ----------
# # # # # # if st.session_state.process_running and not st.session_state.process:
# # # # # #     cmd = [
# # # # # #         r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # # # # #         "-m", model_path,
# # # # # #         "-p", prompt,
# # # # # #         "-n", "1"
# # # # # #     ]
# # # # # #     try:
# # # # # #         process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
# # # # # #         st.session_state.process = process
# # # # # #     except FileNotFoundError:
# # # # # #         st.error("Telemetry executable not found. Check the path in the sidebar.")
# # # # # #         st.session_state.process_running = False

# # # # # # if st.session_state.process:
# # # # # #     process = st.session_state.process
# # # # # #     for line in iter(process.stdout.readline, ''):
# # # # # #         clean = line.strip()
# # # # # #         if not clean:
# # # # # #             continue
# # # # # #         # Store all lines
# # # # # #         st.session_state.console_logs.append(clean)
# # # # # #         # Show full stream in a scrollable text area (NO KEY – prevents duplicate error)
# # # # # #         packet_placeholder.text_area(
# # # # # #             "Full JSON stream",
# # # # # #             value="\n".join(st.session_state.console_logs),
# # # # # #             height=300,
# # # # # #             disabled=True
# # # # # #         )

# # # # # #         # Parse JSON events
# # # # # #         if clean.startswith("{"):
# # # # # #             try:
# # # # # #                 event = json.loads(clean)
# # # # # #                 etype = event.get("type")

# # # # # #                 if etype == "latency":
# # # # # #                     st.session_state.latency_events.append({
# # # # # #                         "layer_id": event["layer_id"],
# # # # # #                         "type": event["layer_type"],
# # # # # #                         "latency_ms": event["latency_ms"],
# # # # # #                         "device": event.get("device", "CPU")
# # # # # #                     })
# # # # # #                     topo_placeholder.code(build_topology(), language="text")
# # # # # #                     flow_fig = create_flow_chart(st.session_state.latency_events)
# # # # # #                     if flow_fig:
# # # # # #                         flow_placeholder.plotly_chart(flow_fig, use_container_width=True)

# # # # # #                 elif etype == "stats":
# # # # # #                     lid = event["layer_id"]
# # # # # #                     st.session_state.stats_events[lid] = event
# # # # # #                     if lid == st.session_state.selected_layer:
# # # # # #                         redraw_metrics()

# # # # # #                 elif etype == "anomaly":
# # # # # #                     st.session_state.anomalies.append({
# # # # # #                         "Timestamp": time.strftime("%H:%M:%S"),
# # # # # #                         "Layer": event.get("layer_id", "N/A"),
# # # # # #                         "Severity": event.get("severity", "?"),
# # # # # #                         "Issue": event.get("issue", "")
# # # # # #                     })
# # # # # #                     anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)

# # # # # #                 elif etype == "attention_matrix":
# # # # # #                     lid = event["layer_id"]
# # # # # #                     st.session_state.attention_events[lid] = event
# # # # # #                     if lid == st.session_state.selected_layer:
# # # # # #                         redraw_attention()

# # # # # #                 elif etype == "generation":
# # # # # #                     st.session_state.generated_text = event.get("text", "")
# # # # # #                     output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")

# # # # # #             except json.JSONDecodeError:
# # # # # #                 pass

# # # # # #     # Process finished
# # # # # #     process.stdout.close()
# # # # # #     process.wait()
# # # # # #     st.session_state.process = None
# # # # # #     st.session_state.process_running = False
# # # # # #     st.success("🎉 Telemetry capture complete.")
# # # # # #     st.balloons()

# # # # # # # ---------- Fallback when idle ----------
# # # # # # else:
# # # # # #     packet_placeholder.info("Awaiting telemetry capture...")
# # # # # #     topo_placeholder.code(build_topology() if st.session_state.latency_events else "No data yet.")
# # # # # #     output_placeholder.info("Model output will appear here after inference.")
# # # # # #     flow_placeholder.info(create_flow_chart(st.session_state.latency_events) or "Flow chart will appear once latency events arrive.")
# # # # # #     attn_placeholder.info("Select a layer to view its attention matrix.")
# # # # # #     metrics_placeholder.info("Select a layer to view runtime metrics.")
# # # # # #     anomaly_placeholder.info("No anomalies yet.")

# # # # # #     if st.session_state.latency_events:
# # # # # #         flow_fig = create_flow_chart(st.session_state.latency_events)
# # # # # #         if flow_fig:
# # # # # #             flow_placeholder.plotly_chart(flow_fig, use_container_width=True)
# # # # # #     redraw_attention()
# # # # # #     redraw_metrics()
# # # # # #     if st.session_state.anomalies:
# # # # # #         anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
# # # # # #     if st.session_state.generated_text:
# # # # # #         output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")

# # # # # import streamlit as st
# # # # # import subprocess
# # # # # import json
# # # # # import numpy as np
# # # # # import plotly.express as px
# # # # # import plotly.graph_objects as go
# # # # # import time
# # # # # import pandas as pd
# # # # # import threading
# # # # # import queue
# # # # # from collections import defaultdict

# # # # # st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# # # # # # ---------- Session state initialisation ----------
# # # # # if "latency_events" not in st.session_state:
# # # # #     st.session_state.latency_events = []
# # # # # if "anomalies" not in st.session_state:
# # # # #     st.session_state.anomalies = []
# # # # # if "attention_events" not in st.session_state:
# # # # #     st.session_state.attention_events = {}
# # # # # if "stats_events" not in st.session_state:
# # # # #     st.session_state.stats_events = {}
# # # # # if "generated_text" not in st.session_state:
# # # # #     st.session_state.generated_text = ""
# # # # # if "selected_layer" not in st.session_state:
# # # # #     st.session_state.selected_layer = 1
# # # # # if "console_logs" not in st.session_state:
# # # # #     st.session_state.console_logs = []

# # # # # # Process control objects (stored in session state for persistence across reruns)
# # # # # if "process" not in st.session_state:
# # # # #     st.session_state.process = None
# # # # # if "line_queue" not in st.session_state:
# # # # #     st.session_state.line_queue = queue.Queue()
# # # # # if "stop_event" not in st.session_state:
# # # # #     st.session_state.stop_event = threading.Event()
# # # # # if "pause_event" not in st.session_state:
# # # # #     st.session_state.pause_event = threading.Event()
# # # # # if "reader_thread" not in st.session_state:
# # # # #     st.session_state.reader_thread = None
# # # # # if "replay_active" not in st.session_state:
# # # # #     st.session_state.replay_active = False
# # # # # if "replay_speed" not in st.session_state:
# # # # #     st.session_state.replay_speed = 100   # ms delay for replay

# # # # # # ---------- Helper functions (no st.session_state in threads) ----------

# # # # # def reader_thread_func(process, q, stop_event, pause_event):
# # # # #     """Runs in a background thread: reads lines from process stdout, puts into queue."""
# # # # #     try:
# # # # #         for line in iter(process.stdout.readline, ''):
# # # # #             if stop_event.is_set():
# # # # #                 process.terminate()
# # # # #                 break
# # # # #             while pause_event.is_set() and not stop_event.is_set():
# # # # #                 time.sleep(0.1)
# # # # #             if stop_event.is_set():
# # # # #                 process.terminate()
# # # # #                 break
# # # # #             clean = line.strip()
# # # # #             if clean:
# # # # #                 q.put(clean)
# # # # #         process.stdout.close()
# # # # #         process.wait()
# # # # #     except Exception:
# # # # #         pass
# # # # #     finally:
# # # # #         # Signal that the process has finished
# # # # #         q.put(None)  # sentinel value

# # # # # def process_event_line(clean):
# # # # #     """Parse a single JSON line and update session state (called from main thread)."""
# # # # #     if not clean.startswith("{"):
# # # # #         return
# # # # #     try:
# # # # #         event = json.loads(clean)
# # # # #         etype = event.get("type")
# # # # #         if etype == "latency":
# # # # #             st.session_state.latency_events.append({
# # # # #                 "layer_id": event["layer_id"],
# # # # #                 "type": event["layer_type"],
# # # # #                 "latency_ms": event["latency_ms"],
# # # # #                 "device": event.get("device", "CPU")
# # # # #             })
# # # # #         elif etype == "stats":
# # # # #             lid = event["layer_id"]
# # # # #             st.session_state.stats_events[lid] = event
# # # # #         elif etype == "anomaly":
# # # # #             st.session_state.anomalies.append({
# # # # #                 "Timestamp": time.strftime("%H:%M:%S"),
# # # # #                 "Layer": event.get("layer_id", "N/A"),
# # # # #                 "Severity": event.get("severity", "?"),
# # # # #                 "Issue": event.get("issue", "")
# # # # #             })
# # # # #         elif etype == "attention_matrix":
# # # # #             lid = event["layer_id"]
# # # # #             st.session_state.attention_events[lid] = event
# # # # #         elif etype == "generation":
# # # # #             st.session_state.generated_text = event.get("text", "")
# # # # #     except json.JSONDecodeError:
# # # # #         pass

# # # # # def build_topology():
# # # # #     layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
# # # # #     if not layers:
# # # # #         return "Awaiting layer data..."
# # # # #     tree = ["▼ model"]
# # # # #     tree.append("  ► embed_tokens")
# # # # #     tree.append("  ▼ layers")
# # # # #     for lid in layers:
# # # # #         marker = "●" if lid == st.session_state.selected_layer else "►"
# # # # #         tree.append(f"   {marker} layers.{lid}")
# # # # #     return "\n".join(tree)

# # # # # def create_flow_chart(events):
# # # # #     if not events:
# # # # #         return None
# # # # #     layers = defaultdict(list)
# # # # #     for ev in events:
# # # # #         layers[ev["layer_id"]].append(ev)
# # # # #     sorted_layers = sorted(layers.items())
# # # # #     fig = go.Figure()
# # # # #     for lid, sub_events in sorted_layers:
# # # # #         for ev in sub_events:
# # # # #             fig.add_trace(go.Bar(
# # # # #                 name=f"Layer {lid} {ev['type']}",
# # # # #                 x=[ev["latency_ms"]],
# # # # #                 y=[f"Layer {lid}"],
# # # # #                 orientation='h',
# # # # #                 marker_color='#636EFA' if ev['type'] == 'Attn' else '#EF553B',
# # # # #                 text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
# # # # #                 textposition='inside',
# # # # #                 showlegend=False
# # # # #             ))
# # # # #     fig.update_layout(
# # # # #         barmode='stack',
# # # # #         title="Per‑Layer Latency Breakdown (Attn + MLP)",
# # # # #         xaxis_title="Latency (ms)",
# # # # #         height=300 + 20 * len(sorted_layers),
# # # # #         margin=dict(l=120, r=20, t=40, b=40)
# # # # #     )
# # # # #     return fig

# # # # # def redraw_attention(placeholder):
# # # # #     selected = st.session_state.selected_layer
# # # # #     if selected in st.session_state.attention_events:
# # # # #         ev = st.session_state.attention_events[selected]
# # # # #         matrix = np.array(ev["matrix"])
# # # # #         fig = px.imshow(
# # # # #             matrix,
# # # # #             labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# # # # #             title=f"Layer {selected} | Attention Matrix (Head {ev.get('head_id','?')})",
# # # # #             color_continuous_scale="Viridis",
# # # # #             height=400
# # # # #         )
# # # # #         placeholder.plotly_chart(fig, use_container_width=True)
# # # # #     else:
# # # # #         placeholder.info(f"No attention data captured for layer {selected}.")

# # # # # def redraw_metrics(placeholder):
# # # # #     selected = st.session_state.selected_layer
# # # # #     if selected in st.session_state.stats_events:
# # # # #         ev = st.session_state.stats_events[selected]
# # # # #         layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == selected]
# # # # #         lat_fig = None
# # # # #         if layer_lat:
# # # # #             df = pd.DataFrame(layer_lat)
# # # # #             lat_fig = px.bar(
# # # # #                 df, x="type", y="latency_ms", color="type",
# # # # #                 title=f"Layer {selected} Sub‑module Latency",
# # # # #                 color_discrete_map={"Attn":"#636EFA", "MLP":"#EF553B"},
# # # # #                 height=200
# # # # #             )
# # # # #         with placeholder.container():
# # # # #             st.json(ev)
# # # # #             if lat_fig:
# # # # #                 st.plotly_chart(lat_fig, use_container_width=True)
# # # # #     else:
# # # # #         placeholder.info(f"No tensor stats captured for layer {selected}.")

# # # # # def update_all_visualizations(topo_ph, packet_ph, flow_ph, attn_ph, metrics_ph, anomaly_ph, output_ph):
# # # # #     topo_ph.code(build_topology(), language="text")
# # # # #     log_text = "\n".join(st.session_state.console_logs[-200:])
# # # # #     packet_ph.text_area("Full JSON stream", value=log_text, height=300, disabled=True)
# # # # #     flow_fig = create_flow_chart(st.session_state.latency_events)
# # # # #     if flow_fig:
# # # # #         flow_ph.plotly_chart(flow_fig, use_container_width=True)
# # # # #     else:
# # # # #         flow_ph.info("No latency data yet.")
# # # # #     redraw_attention(attn_ph)
# # # # #     redraw_metrics(metrics_ph)
# # # # #     if st.session_state.anomalies:
# # # # #         anomaly_ph.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
# # # # #     else:
# # # # #         anomaly_ph.info("No anomalies detected.")
# # # # #     if st.session_state.generated_text:
# # # # #         output_ph.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
# # # # #     else:
# # # # #         output_ph.info("Model output will appear here after inference.")

# # # # # # ---------- UI: Sidebar controls ----------
# # # # # with st.sidebar:
# # # # #     st.title("⚙️ Engine Controls")
# # # # #     prompt = st.text_area(
# # # # #         "Prompt",
# # # # #         placeholder="Type your query here...",
# # # # #         value="Why is the sky blue?",
# # # # #         height=120
# # # # #     )
# # # # #     model_path = st.text_input(
# # # # #         "GGUF Model Path",
# # # # #         value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf"
# # # # #     )
# # # # #     st.markdown("---")
# # # # #     col1, col2 = st.columns(2)
# # # # #     with col1:
# # # # #         if st.button("🚀 Start", use_container_width=True, type="primary"):
# # # # #             # Stop any existing process
# # # # #             if st.session_state.process and st.session_state.process.poll() is None:
# # # # #                 st.session_state.stop_event.set()
# # # # #                 st.session_state.reader_thread.join()
# # # # #             # Reset data
# # # # #             st.session_state.latency_events.clear()
# # # # #             st.session_state.anomalies.clear()
# # # # #             st.session_state.attention_events.clear()
# # # # #             st.session_state.stats_events.clear()
# # # # #             st.session_state.generated_text = ""
# # # # #             st.session_state.console_logs.clear()
# # # # #             st.session_state.replay_active = False
# # # # #             # Create new process
# # # # #             cmd = [
# # # # #                 r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # # # #                 "-m", model_path,
# # # # #                 "-p", prompt,
# # # # #                 "-n", "1"
# # # # #             ]
# # # # #             try:
# # # # #                 proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
# # # # #                 st.session_state.process = proc
# # # # #                 st.session_state.line_queue = queue.Queue()
# # # # #                 st.session_state.stop_event.clear()
# # # # #                 st.session_state.pause_event.clear()
# # # # #                 # Start reader thread
# # # # #                 thread = threading.Thread(
# # # # #                     target=reader_thread_func,
# # # # #                     args=(proc, st.session_state.line_queue, st.session_state.stop_event, st.session_state.pause_event),
# # # # #                     daemon=True
# # # # #                 )
# # # # #                 st.session_state.reader_thread = thread
# # # # #                 thread.start()
# # # # #             except FileNotFoundError:
# # # # #                 st.error("Telemetry executable not found.")
# # # # #     with col2:
# # # # #         if st.button("🛑 Stop", use_container_width=True):
# # # # #             st.session_state.stop_event.set()
# # # # #             if st.session_state.process:
# # # # #                 st.session_state.process.terminate()

# # # # #     # Pause/Resume toggle
# # # # #     if st.session_state.pause_event.is_set():
# # # # #         if st.button("▶️ Resume", use_container_width=True):
# # # # #             st.session_state.pause_event.clear()
# # # # #     else:
# # # # #         if st.button("⏸️ Pause", use_container_width=True):
# # # # #             st.session_state.pause_event.set()

# # # # #     st.markdown("---")
# # # # #     st.subheader("Replay Controls")
# # # # #     repl_col1, repl_col2 = st.columns([1, 1])
# # # # #     with repl_col1:
# # # # #         if st.button("🔄 Replay", use_container_width=True):
# # # # #             st.session_state.replay_active = True
# # # # #     with repl_col2:
# # # # #         st.session_state.replay_speed = st.slider(
# # # # #             "Replay Speed (ms delay)",
# # # # #             min_value=0,
# # # # #             max_value=500,
# # # # #             value=st.session_state.replay_speed,
# # # # #             step=10
# # # # #         )

# # # # #     st.markdown("---")
# # # # #     st.subheader("Active Capture Layer")
# # # # #     st.session_state.selected_layer = st.number_input(
# # # # #         "Layer ID", min_value=0, max_value=99, value=st.session_state.selected_layer, step=1
# # # # #     )

# # # # # # ---------- Main layout placeholders ----------
# # # # # st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

# # # # # col_top1, col_top2 = st.columns([1, 1.5])
# # # # # with col_top1:
# # # # #     st.markdown("### 1. MODEL TOPOLOGY")
# # # # #     topo_placeholder = st.empty()
# # # # # with col_top2:
# # # # #     st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
# # # # #     packet_placeholder = st.empty()

# # # # # st.markdown("---")
# # # # # st.markdown("### 📝 Model Output")
# # # # # output_placeholder = st.empty()
# # # # # st.markdown("---")

# # # # # st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
# # # # # flow_placeholder = st.empty()
# # # # # st.markdown("---")

# # # # # st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
# # # # # attn_placeholder = st.empty()
# # # # # st.markdown("---")

# # # # # col_bot1, col_bot2 = st.columns([1, 1])
# # # # # with col_bot1:
# # # # #     st.markdown("### 5. RUNTIME METRICS INSPECTOR")
# # # # #     metrics_placeholder = st.empty()
# # # # # with col_bot2:
# # # # #     st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
# # # # #     anomaly_placeholder = st.empty()

# # # # # if st.session_state.console_logs:
# # # # #     st.download_button(
# # # # #         "⬇️ Download full telemetry log",
# # # # #         "\n".join(st.session_state.console_logs),
# # # # #         file_name="telemetry_full.jsonl",
# # # # #         mime="text/plain"
# # # # #     )

# # # # # # ---------- Main loop: process events and update UI ----------
# # # # # # 1. Process any new lines from the queue (if live process is running)
# # # # # while not st.session_state.line_queue.empty():
# # # # #     line = st.session_state.line_queue.get_nowait()
# # # # #     if line is None:   # sentinel: process ended
# # # # #         st.session_state.process = None
# # # # #         break
# # # # #     st.session_state.console_logs.append(line)
# # # # #     process_event_line(line)

# # # # # # 2. If replay is active, simulate events from stored log
# # # # # if st.session_state.replay_active and st.session_state.console_logs:
# # # # #     # Replay with delay, checking pause/stop
# # # # #     if not st.session_state.pause_event.is_set() and not st.session_state.stop_event.is_set():
# # # # #         # Replay one event per rerun to keep UI interactive (or a batch)
# # # # #         # We'll use an index stored in session state to avoid re-replaying the whole log
# # # # #         if "replay_index" not in st.session_state:
# # # # #             st.session_state.replay_index = 0
# # # # #         idx = st.session_state.replay_index
# # # # #         if idx < len(st.session_state.console_logs):
# # # # #             # Reset data before first replay event? Usually we replay on top of existing data,
# # # # #             # but user may want to clear. We'll just append (or you could clear at replay start).
# # # # #             if idx == 0:
# # # # #                 # Optionally clear previous events on new replay
# # # # #                 st.session_state.latency_events.clear()
# # # # #                 st.session_state.anomalies.clear()
# # # # #                 st.session_state.attention_events.clear()
# # # # #                 st.session_state.stats_events.clear()
# # # # #                 st.session_state.generated_text = ""
# # # # #             clean = st.session_state.console_logs[idx]
# # # # #             process_event_line(clean)
# # # # #             st.session_state.replay_index += 1
# # # # #             time.sleep(st.session_state.replay_speed / 1000.0)
# # # # #         else:
# # # # #             st.session_state.replay_active = False
# # # # #             st.session_state.replay_index = 0
# # # # #     # If paused, do nothing (user will see the current state)

# # # # # # 3. Update all visualizations
# # # # # update_all_visualizations(
# # # # #     topo_placeholder, packet_placeholder, flow_placeholder,
# # # # #     attn_placeholder, metrics_placeholder, anomaly_placeholder, output_placeholder
# # # # # )

# # # # # # 4. Trigger a rerun to keep live updates
# # # # # if (st.session_state.process is not None and st.session_state.process.poll() is None) or st.session_state.replay_active:
# # # # #     time.sleep(0.2)
# # # # #     st.rerun()

# # # # import streamlit as st
# # # # import subprocess
# # # # import json
# # # # import numpy as np
# # # # import plotly.express as px
# # # # import plotly.graph_objects as go
# # # # import time
# # # # import pandas as pd
# # # # import threading
# # # # import queue
# # # # from collections import defaultdict

# # # # st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# # # # # ---------- Session state ----------
# # # # if "latency_events" not in st.session_state: st.session_state.latency_events = []
# # # # if "anomalies" not in st.session_state: st.session_state.anomalies = []
# # # # if "attention_events" not in st.session_state: st.session_state.attention_events = {}
# # # # if "stats_events" not in st.session_state: st.session_state.stats_events = {}
# # # # if "generated_text" not in st.session_state: st.session_state.generated_text = ""
# # # # if "selected_layer" not in st.session_state: st.session_state.selected_layer = 1
# # # # if "console_logs" not in st.session_state: st.session_state.console_logs = []
# # # # if "process" not in st.session_state: st.session_state.process = None
# # # # if "reader_thread" not in st.session_state: st.session_state.reader_thread = None
# # # # if "capture_done" not in st.session_state: st.session_state.capture_done = False
# # # # if "step" not in st.session_state: st.session_state.step = 0
# # # # if "line_queue" not in st.session_state: st.session_state.line_queue = queue.Queue()

# # # # # ---------- Reader thread ----------
# # # # def reader_thread_func(process, q):
# # # #     try:
# # # #         for line in iter(process.stdout.readline, ''):
# # # #             clean = line.strip()
# # # #             if clean: q.put(clean)
# # # #         process.stdout.close()
# # # #         process.wait()
# # # #     except:
# # # #         pass
# # # #     finally:
# # # #         q.put(None)

# # # # def process_line(clean):
# # # #     if not clean.startswith("{"): return
# # # #     try:
# # # #         event = json.loads(clean)
# # # #         etype = event.get("type")
# # # #         if etype == "latency":
# # # #             st.session_state.latency_events.append({
# # # #                 "layer_id": event["layer_id"], "type": event["layer_type"],
# # # #                 "latency_ms": event["latency_ms"], "device": event.get("device","CPU")
# # # #             })
# # # #         elif etype == "stats":
# # # #             st.session_state.stats_events[event["layer_id"]] = event
# # # #         elif etype == "anomaly":
# # # #             st.session_state.anomalies.append({
# # # #                 "Timestamp": time.strftime("%H:%M:%S"),
# # # #                 "Layer": event.get("layer_id","N/A"),
# # # #                 "Severity": event.get("severity","?"),
# # # #                 "Issue": event.get("issue","")
# # # #             })
# # # #         elif etype == "attention_matrix":
# # # #             st.session_state.attention_events[event["layer_id"]] = event
# # # #         elif etype == "generation":
# # # #             st.session_state.generated_text = event.get("text","")
# # # #     except json.JSONDecodeError:
# # # #         pass

# # # # def rebuild_state(up_to_step):
# # # #     st.session_state.latency_events.clear()
# # # #     st.session_state.anomalies.clear()
# # # #     st.session_state.attention_events.clear()
# # # #     st.session_state.stats_events.clear()
# # # #     st.session_state.generated_text = ""
# # # #     for i in range(min(up_to_step, len(st.session_state.console_logs))):
# # # #         process_line(st.session_state.console_logs[i])

# # # # # ---------- UI Helpers ----------
# # # # def build_topology():
# # # #     layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
# # # #     if not layers: return "Awaiting layer data..."
# # # #     tree = ["▼ model", "  ► embed_tokens", "  ▼ layers"]
# # # #     for lid in layers:
# # # #         marker = "●" if lid == st.session_state.selected_layer else "►"
# # # #         tree.append(f"   {marker} layers.{lid}")
# # # #     return "\n".join(tree)

# # # # def create_flow_chart(events):
# # # #     if not events: return None
# # # #     layers = defaultdict(list)
# # # #     for ev in events: layers[ev["layer_id"]].append(ev)
# # # #     sorted_layers = sorted(layers.items())
# # # #     fig = go.Figure()
# # # #     for lid, sub_events in sorted_layers:
# # # #         for ev in sub_events:
# # # #             fig.add_trace(go.Bar(
# # # #                 name=f"Layer {lid} {ev['type']}",
# # # #                 x=[ev["latency_ms"]],
# # # #                 y=[f"Layer {lid}"],
# # # #                 orientation='h',
# # # #                 marker_color='#636EFA' if ev['type']=='Attn' else '#EF553B',
# # # #                 text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
# # # #                 textposition='inside', showlegend=False
# # # #             ))
# # # #     fig.update_layout(barmode='stack', title="Per‑Layer Latency Breakdown",
# # # #                       xaxis_title="Latency (ms)", height=max(600, 100+25*len(sorted_layers)),
# # # #                       margin=dict(l=120, r=20, t=40, b=40))
# # # #     return fig

# # # # def show_attention(placeholder):
# # # #     sel = st.session_state.selected_layer
# # # #     if sel in st.session_state.attention_events:
# # # #         ev = st.session_state.attention_events[sel]
# # # #         matrix = np.array(ev["matrix"])
# # # #         fig = px.imshow(matrix, labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# # # #                         title=f"Layer {sel} | Attention Matrix (Head {ev.get('head_id','?')})",
# # # #                         color_continuous_scale="Viridis", height=500)
# # # #         placeholder.plotly_chart(fig, use_container_width=True)
# # # #     else:
# # # #         placeholder.info(f"No attention data for layer {sel}. (C++ engine must emit attention_matrix)")

# # # # def show_metrics(placeholder):
# # # #     sel = st.session_state.selected_layer
# # # #     if sel in st.session_state.stats_events:
# # # #         ev = st.session_state.stats_events[sel]
# # # #         layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == sel]
# # # #         lat_fig = None
# # # #         if layer_lat:
# # # #             df = pd.DataFrame(layer_lat)
# # # #             lat_fig = px.bar(df, x="type", y="latency_ms", color="type",
# # # #                              title=f"Layer {sel} Sub‑module Latency",
# # # #                              color_discrete_map={"Attn":"#636EFA","MLP":"#EF553B"}, height=250)
# # # #         with placeholder.container():
# # # #             st.json(ev)
# # # #             if lat_fig: st.plotly_chart(lat_fig, use_container_width=True)
# # # #     else:
# # # #         placeholder.info(f"No tensor stats for layer {sel}. (C++ engine must emit stats)")

# # # # # ---------- Sidebar: Controls + Packet Stream ----------
# # # # with st.sidebar:
# # # #     st.title("⚙️ Engine Controls")
# # # #     prompt = st.text_area("Prompt", placeholder="Type your query here...", value="Why is the sky blue?", height=120)
# # # #     model_path = st.text_input("GGUF Model Path",
# # # #                                value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf")
# # # #     st.markdown("---")
# # # #     if st.button("🚀 Start Capture", use_container_width=True, type="primary"):
# # # #         st.session_state.latency_events.clear()
# # # #         st.session_state.anomalies.clear()
# # # #         st.session_state.attention_events.clear()
# # # #         st.session_state.stats_events.clear()
# # # #         st.session_state.generated_text = ""
# # # #         st.session_state.console_logs.clear()
# # # #         st.session_state.capture_done = False
# # # #         st.session_state.step = 0
# # # #         cmd = [
# # # #             r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # # #             "-m", model_path, "-p", prompt, "-n", "1"
# # # #         ]
# # # #         try:
# # # #             proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
# # # #             st.session_state.process = proc
# # # #             q = queue.Queue()
# # # #             st.session_state.line_queue = q
# # # #             thread = threading.Thread(target=reader_thread_func, args=(proc, q), daemon=True)
# # # #             st.session_state.reader_thread = thread
# # # #             thread.start()
# # # #         except FileNotFoundError:
# # # #             st.error("Telemetry executable not found.")

# # # #     st.markdown("---")
# # # #     st.subheader("Active Capture Layer")
# # # #     st.session_state.selected_layer = st.number_input("Layer ID", min_value=0, max_value=99, value=st.session_state.selected_layer, step=1)

# # # #     st.markdown("---")
# # # #     st.subheader("Live Packet Stream")
# # # #     packet_placeholder_sidebar = st.empty()   # will hold the scrollable text area

# # # # # ---------- Main layout ----------
# # # # st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

# # # # col_top1, col_top2 = st.columns([1, 1.5])
# # # # with col_top1:
# # # #     st.markdown("### 1. MODEL TOPOLOGY")
# # # #     topo_placeholder = st.empty()
# # # # with col_top2:
# # # #     st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
# # # #     # This placeholder is unused now; we'll replace it with an info message or keep it empty
# # # #     main_packet_placeholder = st.empty()
# # # #     main_packet_placeholder.info("Packet stream moved to sidebar for better space.")

# # # # st.markdown("---")
# # # # st.markdown("### 📝 Model Output")
# # # # output_placeholder = st.empty()
# # # # st.markdown("---")

# # # # st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
# # # # flow_placeholder = st.empty()
# # # # st.markdown("---")

# # # # st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
# # # # attn_placeholder = st.empty()
# # # # st.markdown("---")

# # # # col_bot1, col_bot2 = st.columns([1, 1])
# # # # with col_bot1:
# # # #     st.markdown("### 5. RUNTIME METRICS INSPECTOR")
# # # #     metrics_placeholder = st.empty()
# # # # with col_bot2:
# # # #     st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
# # # #     anomaly_placeholder = st.empty()

# # # # if st.session_state.console_logs:
# # # #     st.download_button("⬇️ Download full log", "\n".join(st.session_state.console_logs),
# # # #                        file_name="telemetry_full.jsonl", mime="text/plain")

# # # # # ---------- Process incoming lines ----------
# # # # if st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
# # # #     while not st.session_state.line_queue.empty():
# # # #         line = st.session_state.line_queue.get_nowait()
# # # #         if line is None:
# # # #             st.session_state.capture_done = True
# # # #             st.session_state.process = None
# # # #             break
# # # #         st.session_state.console_logs.append(line)
# # # #     st.session_state.step = len(st.session_state.console_logs)
# # # # else:
# # # #     if st.session_state.process and st.session_state.process.poll() is not None:
# # # #         st.session_state.capture_done = True
# # # #         st.session_state.process = None

# # # # # Rebuild state for current step
# # # # total_steps = len(st.session_state.console_logs)
# # # # if total_steps > 0:
# # # #     # Step slider + plus/minus buttons in sidebar below stream
# # # #     with st.sidebar:
# # # #         st.markdown("---")
# # # #         st.subheader("Step Navigation")
# # # #         col_btn1, col_btn2, col_btn3 = st.columns([1,2,1])
# # # #         with col_btn1:
# # # #             if st.button("−", help="Previous step"):
# # # #                 if st.session_state.step > 0:
# # # #                     st.session_state.step -= 1
# # # #         with col_btn3:
# # # #             if st.button("+", help="Next step"):
# # # #                 if st.session_state.step < total_steps:
# # # #                     st.session_state.step += 1
# # # #         st.session_state.step = st.slider(
# # # #             "Step", min_value=0, max_value=total_steps,
# # # #             value=st.session_state.step,
# # # #             step=1, disabled=not st.session_state.capture_done,
# # # #             help="Move to a specific event. Only enabled after capture finishes."
# # # #         )
# # # #     rebuild_state(st.session_state.step)

# # # # # ---------- Update all visualizations ----------
# # # # # Sidebar packet stream
# # # # log_text_sidebar = "\n".join(st.session_state.console_logs[-30:])  # show last 30 lines
# # # # packet_placeholder_sidebar.text_area("Stream", value=log_text_sidebar, height=250, disabled=True)

# # # # # Main topology
# # # # topo_placeholder.code(build_topology(), language="text")

# # # # # Flow chart
# # # # flow_fig = create_flow_chart(st.session_state.latency_events)
# # # # if flow_fig:
# # # #     flow_placeholder.plotly_chart(flow_fig, use_container_width=True)
# # # # else:
# # # #     flow_placeholder.info("No latency data yet.")

# # # # # Attention matrix
# # # # show_attention(attn_placeholder)

# # # # # Metrics
# # # # show_metrics(metrics_placeholder)

# # # # # Anomalies
# # # # if st.session_state.anomalies:
# # # #     anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
# # # # else:
# # # #     anomaly_placeholder.info("No anomalies detected.")

# # # # # Model output
# # # # if st.session_state.generated_text:
# # # #     output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
# # # # else:
# # # #     output_placeholder.info("Model output will appear after inference.")

# # # # # Auto‑rerun while capturing
# # # # if not st.session_state.capture_done and st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
# # # #     time.sleep(0.2)
# # # #     st.rerun()

# # # import streamlit as st
# # # import subprocess
# # # import json
# # # import numpy as np
# # # import plotly.express as px
# # # import plotly.graph_objects as go
# # # import time
# # # import pandas as pd
# # # import threading
# # # import queue
# # # from collections import defaultdict

# # # st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# # # # ---------- Session state ----------
# # # if "latency_events" not in st.session_state:
# # #     st.session_state.latency_events = []
# # # if "anomalies" not in st.session_state:
# # #     st.session_state.anomalies = []
# # # if "attention_events" not in st.session_state:
# # #     st.session_state.attention_events = {}   # layer_id -> event
# # # if "stats_events" not in st.session_state:
# # #     st.session_state.stats_events = {}       # layer_id -> event
# # # if "generated_text" not in st.session_state:
# # #     st.session_state.generated_text = ""
# # # if "selected_layer" not in st.session_state:
# # #     st.session_state.selected_layer = 1
# # # if "console_logs" not in st.session_state:
# # #     st.session_state.console_logs = []       # all raw lines

# # # # Process control
# # # if "process" not in st.session_state:
# # #     st.session_state.process = None
# # # if "reader_thread" not in st.session_state:
# # #     st.session_state.reader_thread = None
# # # if "capture_done" not in st.session_state:
# # #     st.session_state.capture_done = False

# # # # Step navigation
# # # if "step" not in st.session_state:
# # #     st.session_state.step = 0

# # # # Thread‑safe queue
# # # if "line_queue" not in st.session_state:
# # #     st.session_state.line_queue = queue.Queue()

# # # # ---------- Background reader thread ----------
# # # def reader_thread_func(process, q):
# # #     try:
# # #         for line in iter(process.stdout.readline, ''):
# # #             clean = line.strip()
# # #             if clean:
# # #                 q.put(clean)
# # #         process.stdout.close()
# # #         process.wait()
# # #     except Exception:
# # #         pass
# # #     finally:
# # #         q.put(None)  # sentinel

# # # # ---------- Process one JSON line ----------
# # # def process_line(clean):
# # #     if not clean.startswith("{"):
# # #         return
# # #     try:
# # #         event = json.loads(clean)
# # #         etype = event.get("type")
# # #         if etype == "latency":
# # #             st.session_state.latency_events.append({
# # #                 "layer_id": event["layer_id"],
# # #                 "type": event["layer_type"],
# # #                 "latency_ms": event["latency_ms"],
# # #                 "device": event.get("device", "CPU")
# # #             })
# # #         elif etype == "stats":
# # #             lid = event["layer_id"]
# # #             st.session_state.stats_events[lid] = event
# # #         elif etype == "anomaly":
# # #             st.session_state.anomalies.append({
# # #                 "Timestamp": time.strftime("%H:%M:%S"),
# # #                 "Layer": event.get("layer_id", "N/A"),
# # #                 "Severity": event.get("severity", "?"),
# # #                 "Issue": event.get("issue", "")
# # #             })
# # #         elif etype == "attention_matrix":
# # #             lid = event["layer_id"]
# # #             st.session_state.attention_events[lid] = event
# # #         elif etype == "generation":
# # #             st.session_state.generated_text = event.get("text", "")
# # #     except json.JSONDecodeError:
# # #         pass

# # # # ---------- Rebuild all events up to a given step ----------
# # # def rebuild_state(up_to_step):
# # #     st.session_state.latency_events.clear()
# # #     st.session_state.anomalies.clear()
# # #     st.session_state.attention_events.clear()
# # #     st.session_state.stats_events.clear()
# # #     st.session_state.generated_text = ""
# # #     for i in range(min(up_to_step, len(st.session_state.console_logs))):
# # #         process_line(st.session_state.console_logs[i])

# # # # ---------- Visualisation helpers ----------
# # # def build_topology():
# # #     layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
# # #     if not layers:
# # #         return "Awaiting layer data..."
# # #     tree = ["▼ model"]
# # #     tree.append("  ► embed_tokens")
# # #     tree.append("  ▼ layers")
# # #     for lid in layers:
# # #         marker = "●" if lid == st.session_state.selected_layer else "►"
# # #         tree.append(f"   {marker} layers.{lid}")
# # #     return "\n".join(tree)

# # # def create_flow_chart(events):
# # #     if not events:
# # #         return None
# # #     layers = defaultdict(list)
# # #     for ev in events:
# # #         layers[ev["layer_id"]].append(ev)
# # #     sorted_layers = sorted(layers.items())
# # #     fig = go.Figure()
# # #     for lid, sub_events in sorted_layers:
# # #         for ev in sub_events:
# # #             fig.add_trace(go.Bar(
# # #                 name=f"Layer {lid} {ev['type']}",
# # #                 x=[ev["latency_ms"]],
# # #                 y=[f"Layer {lid}"],
# # #                 orientation='h',
# # #                 marker_color='#636EFA' if ev['type'] == 'Attn' else '#EF553B',
# # #                 text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
# # #                 textposition='inside',
# # #                 showlegend=False
# # #             ))
# # #     fig.update_layout(
# # #         barmode='stack',
# # #         title="Per‑Layer Latency Breakdown (Attn + MLP)",
# # #         xaxis_title="Latency (ms)",
# # #         height=max(600, 100 + 25 * len(sorted_layers)),
# # #         margin=dict(l=120, r=20, t=40, b=40)
# # #     )
# # #     return fig

# # # def show_attention(placeholder):
# # #     sel = st.session_state.selected_layer
# # #     if sel in st.session_state.attention_events:
# # #         ev = st.session_state.attention_events[sel]
# # #         matrix = np.array(ev["matrix"])
# # #         fig = px.imshow(
# # #             matrix,
# # #             labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# # #             title=f"Layer {sel} | Attention Matrix (Head {ev.get('head_id','?')})",
# # #             color_continuous_scale="Viridis",
# # #             height=500
# # #         )
# # #         placeholder.plotly_chart(fig, use_container_width=True)
# # #     else:
# # #         placeholder.info(
# # #             f"No attention data for layer {sel}.\n\n"
# # #             "The C++ engine must emit an `attention_matrix` event for this layer."
# # #         )

# # # def show_metrics(placeholder):
# # #     sel = st.session_state.selected_layer
# # #     if sel in st.session_state.stats_events:
# # #         ev = st.session_state.stats_events[sel]
# # #         layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == sel]
# # #         lat_fig = None
# # #         if layer_lat:
# # #             df = pd.DataFrame(layer_lat)
# # #             lat_fig = px.bar(
# # #                 df, x="type", y="latency_ms", color="type",
# # #                 title=f"Layer {sel} Sub‑module Latency",
# # #                 color_discrete_map={"Attn":"#636EFA", "MLP":"#EF553B"},
# # #                 height=250
# # #             )
# # #         with placeholder.container():
# # #             st.json(ev)
# # #             if lat_fig:
# # #                 st.plotly_chart(lat_fig, use_container_width=True)
# # #     else:
# # #         placeholder.info(
# # #             f"No tensor stats for layer {sel}.\n\n"
# # #             "The C++ engine must emit a `stats` event for this layer."
# # #         )

# # # # ---------- Sidebar controls ----------
# # # with st.sidebar:
# # #     st.title("⚙️ Engine Controls")
# # #     prompt = st.text_area(
# # #         "Prompt", placeholder="Type your query here...",
# # #         value="Why is the sky blue?", height=120
# # #     )
# # #     model_path = st.text_input(
# # #         "GGUF Model Path",
# # #         value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf"
# # #     )
# # #     st.markdown("---")
# # #     if st.button("🚀 Start Capture", use_container_width=True, type="primary"):
# # #         # Reset all state
# # #         st.session_state.latency_events.clear()
# # #         st.session_state.anomalies.clear()
# # #         st.session_state.attention_events.clear()
# # #         st.session_state.stats_events.clear()
# # #         st.session_state.generated_text = ""
# # #         st.session_state.console_logs.clear()
# # #         st.session_state.capture_done = False
# # #         st.session_state.step = 0

# # #         cmd = [
# # #             r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# # #             "-m", model_path,
# # #             "-p", prompt,
# # #             "-n", "1"
# # #         ]
# # #         try:
# # #             proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
# # #             st.session_state.process = proc
# # #             q = queue.Queue()
# # #             st.session_state.line_queue = q
# # #             thread = threading.Thread(target=reader_thread_func, args=(proc, q), daemon=True)
# # #             st.session_state.reader_thread = thread
# # #             thread.start()
# # #         except FileNotFoundError:
# # #             st.error("Telemetry executable not found. Check the path.")

# # #     st.markdown("---")
# # #     st.subheader("Active Capture Layer")
# # #     st.session_state.selected_layer = st.number_input(
# # #         "Layer ID", min_value=0, max_value=99, value=st.session_state.selected_layer, step=1
# # #     )

# # #     # Step navigation (only after capture is done)
# # #     total_steps = len(st.session_state.console_logs)
# # #     if total_steps > 0:
# # #         st.markdown("---")
# # #         st.subheader("Step Navigation")
# # #         col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
# # #         with col_btn1:
# # #             if st.button("−", help="Previous step"):
# # #                 if st.session_state.step > 0:
# # #                     st.session_state.step -= 1
# # #         with col_btn3:
# # #             if st.button("+", help="Next step"):
# # #                 if st.session_state.step < total_steps:
# # #                     st.session_state.step += 1
# # #         st.session_state.step = st.slider(
# # #             "Step", min_value=0, max_value=total_steps,
# # #             value=st.session_state.step,
# # #             step=1,
# # #             disabled=not st.session_state.capture_done,
# # #             help="Move to a specific event. Only enabled after capture finishes."
# # #         )

# # # # ---------- Main layout ----------
# # # st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

# # # # Row 1: Topology + Live Packet Stream
# # # col_top1, col_top2 = st.columns([1, 1.5])
# # # with col_top1:
# # #     st.markdown("### 1. MODEL TOPOLOGY")
# # #     topo_placeholder = st.empty()
# # # with col_top2:
# # #     st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
# # #     packet_placeholder = st.empty()

# # # # Model Output
# # # st.markdown("---")
# # # st.markdown("### 📝 Model Output")
# # # output_placeholder = st.empty()
# # # st.markdown("---")

# # # # Flow chart
# # # st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
# # # flow_placeholder = st.empty()
# # # st.markdown("---")

# # # # Attention Matrix
# # # st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
# # # attn_placeholder = st.empty()
# # # st.markdown("---")

# # # # Metrics + Anomalies
# # # col_bot1, col_bot2 = st.columns([1, 1])
# # # with col_bot1:
# # #     st.markdown("### 5. RUNTIME METRICS INSPECTOR")
# # #     metrics_placeholder = st.empty()
# # # with col_bot2:
# # #     st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
# # #     anomaly_placeholder = st.empty()

# # # # Download full log
# # # if st.session_state.console_logs:
# # #     st.download_button(
# # #         "⬇️ Download full telemetry log",
# # #         "\n".join(st.session_state.console_logs),
# # #         file_name="telemetry_full.jsonl",
# # #         mime="text/plain"
# # #     )

# # # # ---------- Process incoming lines from background thread ----------
# # # if st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
# # #     # Still capturing: drain queue and add to logs
# # #     while not st.session_state.line_queue.empty():
# # #         line = st.session_state.line_queue.get_nowait()
# # #         if line is None:   # process finished
# # #             st.session_state.capture_done = True
# # #             st.session_state.process = None
# # #             break
# # #         st.session_state.console_logs.append(line)
# # #     # Auto‑step to the end while capturing, so dashboard shows all events
# # #     st.session_state.step = len(st.session_state.console_logs)
# # # else:
# # #     if st.session_state.process and st.session_state.process.poll() is not None:
# # #         st.session_state.capture_done = True
# # #         st.session_state.process = None

# # # # Rebuild state based on current step
# # # if len(st.session_state.console_logs) > 0:
# # #     rebuild_state(st.session_state.step)

# # # # ---------- Update all visualisations ----------
# # # # Topology
# # # topo_placeholder.code(build_topology(), language="text")

# # # # Live packet stream (last 200 lines) – keep in main area
# # # log_text = "\n".join(st.session_state.console_logs[-200:])
# # # packet_placeholder.text_area("Full JSON stream", value=log_text, height=300, disabled=True)

# # # # Flow chart
# # # flow_fig = create_flow_chart(st.session_state.latency_events)
# # # if flow_fig:
# # #     flow_placeholder.plotly_chart(flow_fig, use_container_width=True)
# # # else:
# # #     flow_placeholder.info("No latency data yet.")

# # # # Attention matrix
# # # show_attention(attn_placeholder)

# # # # Metrics
# # # show_metrics(metrics_placeholder)

# # # # Anomaly ledger
# # # if st.session_state.anomalies:
# # #     anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
# # # else:
# # #     anomaly_placeholder.info("No anomalies detected.")

# # # # Model output
# # # if st.session_state.generated_text:
# # #     output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
# # # else:
# # #     output_placeholder.info(
# # #         "Model output will appear here after inference.\n\n"
# # #         "The C++ engine must emit a `generation` event at the end of the run."
# # #     )

# # # # Auto‑rerun while capturing
# # # if not st.session_state.capture_done and st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
# # #     time.sleep(0.2)
# # #     st.rerun()


# # import streamlit as st
# # import subprocess
# # import json
# # import numpy as np
# # import plotly.express as px
# # import plotly.graph_objects as go
# # import time
# # import pandas as pd
# # import threading
# # import queue
# # from collections import defaultdict

# # st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# # # ---------- Session state ----------
# # if "latency_events" not in st.session_state:
# #     st.session_state.latency_events = []
# # if "anomalies" not in st.session_state:
# #     st.session_state.anomalies = []
# # if "attention_events" not in st.session_state:
# #     st.session_state.attention_events = {}    # layer_id -> event
# # if "stats_events" not in st.session_state:
# #     st.session_state.stats_events = {}        # layer_id -> event
# # if "generated_text" not in st.session_state:
# #     st.session_state.generated_text = ""
# # if "selected_layer" not in st.session_state:
# #     st.session_state.selected_layer = 12      # default to a layer known to have attention
# # if "console_logs" not in st.session_state:
# #     st.session_state.console_logs = []

# # if "process" not in st.session_state:
# #     st.session_state.process = None
# # if "reader_thread" not in st.session_state:
# #     st.session_state.reader_thread = None
# # if "capture_done" not in st.session_state:
# #     st.session_state.capture_done = False
# # if "step" not in st.session_state:
# #     st.session_state.step = 0
# # if "line_queue" not in st.session_state:
# #     st.session_state.line_queue = queue.Queue()

# # # ---------- Background reader ----------
# # def reader_thread_func(process, q):
# #     try:
# #         for line in iter(process.stdout.readline, ''):
# #             clean = line.strip()
# #             if clean: q.put(clean)
# #         process.stdout.close()
# #         process.wait()
# #     except: pass
# #     finally:
# #         q.put(None)

# # def process_line(clean):
# #     if not clean.startswith("{"): return
# #     try:
# #         event = json.loads(clean)
# #         etype = event.get("type")
# #         if etype == "latency":
# #             st.session_state.latency_events.append({
# #                 "layer_id": event["layer_id"], "type": event["layer_type"],
# #                 "latency_ms": event["latency_ms"], "device": event.get("device","CPU")
# #             })
# #         elif etype == "stats":
# #             st.session_state.stats_events[event["layer_id"]] = event
# #         elif etype == "anomaly":
# #             st.session_state.anomalies.append({
# #                 "Timestamp": time.strftime("%H:%M:%S"),
# #                 "Layer": event.get("layer_id","N/A"),
# #                 "Severity": event.get("severity","?"),
# #                 "Issue": event.get("issue","")
# #             })
# #         elif etype == "attention_matrix":
# #             st.session_state.attention_events[event["layer_id"]] = event
# #         elif etype == "generation":
# #             st.session_state.generated_text = event.get("text","")
# #     except json.JSONDecodeError: pass

# # def rebuild_state(up_to_step):
# #     st.session_state.latency_events.clear()
# #     st.session_state.anomalies.clear()
# #     st.session_state.attention_events.clear()
# #     st.session_state.stats_events.clear()
# #     st.session_state.generated_text = ""
# #     for i in range(min(up_to_step, len(st.session_state.console_logs))):
# #         process_line(st.session_state.console_logs[i])

# # # ---------- Visualisation helpers ----------
# # def build_topology():
# #     layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
# #     if not layers: return "Awaiting layer data..."
# #     tree = ["▼ model", "  ► embed_tokens", "  ▼ layers"]
# #     for lid in layers:
# #         marker = "●" if lid == st.session_state.selected_layer else "►"
# #         tree.append(f"   {marker} layers.{lid}")
# #     return "\n".join(tree)

# # def create_flow_chart(events):
# #     if not events: return None
# #     layers = defaultdict(list)
# #     for ev in events: layers[ev["layer_id"]].append(ev)
# #     sorted_layers = sorted(layers.items())
# #     fig = go.Figure()
# #     for lid, sub_events in sorted_layers:
# #         for ev in sub_events:
# #             fig.add_trace(go.Bar(
# #                 name=f"Layer {lid} {ev['type']}",
# #                 x=[ev["latency_ms"]],
# #                 y=[f"Layer {lid}"],
# #                 orientation='h',
# #                 marker_color='#636EFA' if ev['type']=='Attn' else '#EF553B',
# #                 text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
# #                 textposition='inside', showlegend=False
# #             ))
# #     fig.update_layout(barmode='stack', title="Per‑Layer Latency Breakdown",
# #                       xaxis_title="Latency (ms)", height=max(600, 100+25*len(sorted_layers)),
# #                       margin=dict(l=120, r=20, t=40, b=40))
# #     return fig

# # def show_attention(placeholder):
# #     sel = st.session_state.selected_layer
# #     if sel in st.session_state.attention_events:
# #         ev = st.session_state.attention_events[sel]
# #         matrix = np.array(ev["matrix"])
# #         fig = px.imshow(matrix, labels=dict(x="Key Tokens", y="Query Tokens", color="Weight"),
# #                         title=f"Layer {sel} | Attention Matrix (Head {ev.get('head_id','?')})",
# #                         color_continuous_scale="Viridis", height=500)
# #         placeholder.plotly_chart(fig, use_container_width=True)
# #     else:
# #         available = sorted(st.session_state.attention_events.keys())
# #         msg = f"No attention data for layer {sel}."
# #         if available:
# #             msg += f" Available layers: {', '.join(map(str, available))}."
# #         placeholder.info(msg)

# # def show_metrics(placeholder):
# #     sel = st.session_state.selected_layer
# #     if sel in st.session_state.stats_events:
# #         ev = st.session_state.stats_events[sel]
# #         layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == sel]
# #         lat_fig = None
# #         if layer_lat:
# #             df = pd.DataFrame(layer_lat)
# #             lat_fig = px.bar(df, x="type", y="latency_ms", color="type",
# #                              title=f"Layer {sel} Sub‑module Latency",
# #                              color_discrete_map={"Attn":"#636EFA","MLP":"#EF553B"}, height=250)
# #         with placeholder.container():
# #             st.json(ev)
# #             if lat_fig: st.plotly_chart(lat_fig, use_container_width=True)
# #     else:
# #         placeholder.info(f"No tensor stats for layer {sel}.")

# # # ---------- Sidebar ----------
# # with st.sidebar:
# #     st.title("⚙️ Engine Controls")
# #     prompt = st.text_area("Prompt", placeholder="Type your query here...", value="Why is the sky blue?", height=120)
# #     model_path = st.text_input("GGUF Model Path",
# #                                value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf")
# #     st.markdown("---")
# #     if st.button("🚀 Start Capture", use_container_width=True, type="primary"):
# #         st.session_state.latency_events.clear()
# #         st.session_state.anomalies.clear()
# #         st.session_state.attention_events.clear()
# #         st.session_state.stats_events.clear()
# #         st.session_state.generated_text = ""
# #         st.session_state.console_logs.clear()
# #         st.session_state.capture_done = False
# #         st.session_state.step = 0

# #         cmd = [
# #             r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
# #             "-m", model_path, "-p", prompt, "-n", "1"
# #         ]
# #         try:
# #             proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
# #             st.session_state.process = proc
# #             q = queue.Queue()
# #             st.session_state.line_queue = q
# #             thread = threading.Thread(target=reader_thread_func, args=(proc, q), daemon=True)
# #             st.session_state.reader_thread = thread
# #             thread.start()
# #         except FileNotFoundError:
# #             st.error("Telemetry executable not found.")

# #     st.markdown("---")
# #     st.subheader("Active Capture Layer")
# #     st.session_state.selected_layer = st.number_input("Layer ID", min_value=0, max_value=99, value=st.session_state.selected_layer, step=1)

# #     total_steps = len(st.session_state.console_logs)
# #     if total_steps > 0:
# #         st.markdown("---")
# #         st.subheader("Step Navigation")
# #         col_btn1, col_btn2, col_btn3 = st.columns([1,2,1])
# #         with col_btn1:
# #             if st.button("−", help="Previous step"):
# #                 if st.session_state.step > 0: st.session_state.step -= 1
# #         with col_btn3:
# #             if st.button("+", help="Next step"):
# #                 if st.session_state.step < total_steps: st.session_state.step += 1
# #         st.session_state.step = st.slider("Step", min_value=0, max_value=total_steps,
# #                                           value=st.session_state.step, step=1,
# #                                           disabled=not st.session_state.capture_done,
# #                                           help="Only enabled after capture finishes.")

# # # ---------- Main layout ----------
# # st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

# # col_top1, col_top2 = st.columns([1, 1.5])
# # with col_top1:
# #     st.markdown("### 1. MODEL TOPOLOGY")
# #     topo_placeholder = st.empty()
# # with col_top2:
# #     st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
# #     packet_placeholder = st.empty()

# # st.markdown("---")
# # st.markdown("### 📝 Model Output")
# # output_placeholder = st.empty()
# # st.markdown("---")

# # st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
# # flow_placeholder = st.empty()
# # st.markdown("---")

# # st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
# # attn_placeholder = st.empty()
# # st.markdown("---")

# # col_bot1, col_bot2 = st.columns([1, 1])
# # with col_bot1:
# #     st.markdown("### 5. RUNTIME METRICS INSPECTOR")
# #     metrics_placeholder = st.empty()
# # with col_bot2:
# #     st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
# #     anomaly_placeholder = st.empty()

# # if st.session_state.console_logs:
# #     st.download_button("⬇️ Download full log", "\n".join(st.session_state.console_logs),
# #                        file_name="telemetry_full.jsonl", mime="text/plain")

# # # ---------- Process incoming lines ----------
# # if st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
# #     while not st.session_state.line_queue.empty():
# #         line = st.session_state.line_queue.get_nowait()
# #         if line is None:
# #             st.session_state.capture_done = True
# #             st.session_state.process = None
# #             break
# #         st.session_state.console_logs.append(line)
# #     st.session_state.step = len(st.session_state.console_logs)
# # else:
# #     if st.session_state.process and st.session_state.process.poll() is not None:
# #         st.session_state.capture_done = True
# #         st.session_state.process = None

# # if len(st.session_state.console_logs) > 0:
# #     rebuild_state(st.session_state.step)

# # # ---------- Update visualisations ----------
# # topo_placeholder.code(build_topology(), language="text")
# # log_text = "\n".join(st.session_state.console_logs[-200:])
# # packet_placeholder.text_area("Full JSON stream", value=log_text, height=300, disabled=True)

# # flow_fig = create_flow_chart(st.session_state.latency_events)
# # if flow_fig:
# #     flow_placeholder.plotly_chart(flow_fig, use_container_width=True)
# # else:
# #     flow_placeholder.info("No latency data yet.")

# # show_attention(attn_placeholder)
# # show_metrics(metrics_placeholder)

# # if st.session_state.anomalies:
# #     anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
# # else:
# #     anomaly_placeholder.info("No anomalies detected.")

# # if st.session_state.generated_text:
# #     output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
# # else:
# #     output_placeholder.info("Model output will appear after inference (generation event).")

# # if not st.session_state.capture_done and st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
# #     time.sleep(0.2)
# #     st.rerun()

# import streamlit as st
# import subprocess
# import json
# import numpy as np
# import plotly.express as px
# import plotly.graph_objects as go
# import time
# import pandas as pd
# import threading
# import queue
# from collections import defaultdict

# st.set_page_config(layout="wide", page_title="LLM Core‑Graph Telemetry")

# # ---------- Session state ----------
# if "latency_events" not in st.session_state:
#     st.session_state.latency_events = []
# if "anomalies" not in st.session_state:
#     st.session_state.anomalies = []
# if "attention_events" not in st.session_state:
#     st.session_state.attention_events = {}    # layer_id -> event
# if "stats_events" not in st.session_state:
#     st.session_state.stats_events = {}        # layer_id -> event
# if "generated_text" not in st.session_state:
#     st.session_state.generated_text = ""
# if "selected_layer" not in st.session_state:
#     st.session_state.selected_layer = 0
# if "console_logs" not in st.session_state:
#     st.session_state.console_logs = []
# if "process" not in st.session_state:
#     st.session_state.process = None
# if "reader_thread" not in st.session_state:
#     st.session_state.reader_thread = None
# if "capture_done" not in st.session_state:
#     st.session_state.capture_done = False
# if "step" not in st.session_state:
#     st.session_state.step = 0
# if "line_queue" not in st.session_state:
#     st.session_state.line_queue = queue.Queue()

# # ---------- Background reader ----------
# def reader_thread_func(process, q):
#     try:
#         for line in iter(process.stdout.readline, ''):
#             clean = line.strip()
#             if clean:
#                 q.put(clean)
#         process.stdout.close()
#         process.wait()
#     except Exception:
#         pass
#     finally:
#         q.put(None)

# def process_line(clean):
#     """Parse a JSON line from the C++ telemetry and update session state."""
#     if not clean.startswith("{"):
#         return
#     try:
#         event = json.loads(clean)
#         etype = event.get("type")
#         if etype == "latency":
#             st.session_state.latency_events.append({
#                 "layer_id": event["layer_id"],
#                 "type": event["layer_type"],
#                 "latency_ms": event["latency_ms"],
#                 "device": event.get("device", "CPU")
#             })
#         elif etype == "stats":
#             st.session_state.stats_events[event["layer_id"]] = event
#         elif etype == "anomaly":
#             st.session_state.anomalies.append({
#                 "Timestamp": time.strftime("%H:%M:%S"),
#                 "Layer": event.get("layer_id", "N/A"),
#                 "Severity": event.get("severity", "?"),
#                 "Issue": event.get("issue", "")
#             })
#         elif etype == "attention_matrix":
#             st.session_state.attention_events[event["layer_id"]] = event
#         elif etype == "generation":
#             st.session_state.generated_text = event.get("text", "")
#     except json.JSONDecodeError:
#         pass

# def rebuild_state(up_to_step):
#     """Replay logged lines up to the given step to reconstruct state."""
#     st.session_state.latency_events.clear()
#     st.session_state.anomalies.clear()
#     st.session_state.attention_events.clear()
#     st.session_state.stats_events.clear()
#     st.session_state.generated_text = ""
#     for i in range(min(up_to_step, len(st.session_state.console_logs))):
#         process_line(st.session_state.console_logs[i])

# # ---------- Visualization helpers ----------
# def build_topology():
#     layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
#     if not layers:
#         return "Awaiting layer data..."
#     tree = ["▼ model", "  ► embed_tokens", "  ▼ layers"]
#     for lid in layers:
#         marker = "●" if lid == st.session_state.selected_layer else "►"
#         tree.append(f"   {marker} layers.{lid}")
#     return "\n".join(tree)

# def create_flow_chart(events):
#     if not events:
#         return None
#     layers = defaultdict(list)
#     for ev in events:
#         layers[ev["layer_id"]].append(ev)
#     sorted_layers = sorted(layers.items())
#     fig = go.Figure()
#     for lid, sub_events in sorted_layers:
#         for ev in sub_events:
#             fig.add_trace(go.Bar(
#                 name=f"Layer {lid} {ev['type']}",
#                 x=[ev["latency_ms"]],
#                 y=[f"Layer {lid}"],
#                 orientation='h',
#                 marker_color='#636EFA' if ev['type'] == 'Attn' else '#EF553B',
#                 text=f"{ev['type']} {ev['latency_ms']:.2f} ms",
#                 textposition='inside',
#                 showlegend=False
#             ))
#     fig.update_layout(
#         barmode='stack',
#         title="Per‑Layer Latency Breakdown",
#         xaxis_title="Latency (ms)",
#         height=max(600, 100 + 25 * len(sorted_layers)),
#         margin=dict(l=120, r=20, t=40, b=40)
#     )
#     return fig


# def show_attention(placeholder):
#     sel = st.session_state.selected_layer
#     if sel in st.session_state.attention_events:
#         ev = st.session_state.attention_events[sel]
#         matrix = np.array(ev["matrix"])
#         n_rows, n_cols = matrix.shape          # e.g. 4x4 or less
        
#         tokens = ev.get("tokens", [])
#         # Pad or truncate tokens to match matrix dimensions
#         if len(tokens) < n_rows:
#             tokens += [f"T{i}" for i in range(len(tokens), n_rows)]
#         elif len(tokens) > n_rows:
#             tokens = tokens[:n_rows]
        
#         # For x-axis (keys) we need exactly n_cols tokens
#         x_tokens = tokens[:n_cols] if len(tokens) >= n_cols else tokens + [f"T{i}" for i in range(len(tokens), n_cols)]
        
#         fig = px.imshow(
#             matrix,
#             x=x_tokens,
#             y=tokens[:n_rows],
#             labels=dict(x="Key Tokens", y="Query Tokens", color="Attention Weight"),
#             title=f"Layer {sel} | Attention Matrix (Head {ev.get('head_id', 0)})",
#             color_continuous_scale="Viridis",
#             height=500,
#             aspect="auto"
#         )
#         fig.update_xaxes(side="top")
#         placeholder.plotly_chart(fig, use_container_width=True)
#     else:
#         available = sorted(st.session_state.attention_events.keys())
#         msg = f"No attention data for layer {sel}."
#         if available:
#             msg += f" Available layers: {', '.join(map(str, available))}."
#         placeholder.info(msg)
# def show_attention(placeholder):
#     sel = st.session_state.selected_layer
#     if sel in st.session_state.attention_events:
#         ev = st.session_state.attention_events[sel]
#         matrix = np.array(ev["matrix"])
#         tokens = ev.get("tokens", [f"T{i}" for i in range(matrix.shape[0])])
#         # Ensure token list matches matrix dimensions
#         if len(tokens) < matrix.shape[0]:
#             tokens += [f"T{i}" for i in range(len(tokens), matrix.shape[0])]
#         fig = px.imshow(
#             matrix,
#             x=tokens[:matrix.shape[1]],
#             y=tokens[:matrix.shape[0]],
#             labels=dict(x="Key Tokens", y="Query Tokens", color="Attention Weight"),
#             title=f"Layer {sel} | Attention Matrix (Head {ev.get('head_id', 0)})",
#             color_continuous_scale="Viridis",
#             height=500,
#             aspect="auto"
#         )
#         fig.update_xaxes(side="top")
#         placeholder.plotly_chart(fig, use_container_width=True)
#     else:
#         available = sorted(st.session_state.attention_events.keys())
#         msg = f"No attention data for layer {sel}."
#         if available:
#             msg += f" Available layers: {', '.join(map(str, available))}."
#         placeholder.info(msg)

# def show_metrics(placeholder):
#     sel = st.session_state.selected_layer
#     if sel in st.session_state.stats_events:
#         ev = st.session_state.stats_events[sel]
#         layer_lat = [e for e in st.session_state.latency_events if e["layer_id"] == sel]
#         lat_fig = None
#         if layer_lat:
#             df = pd.DataFrame(layer_lat)
#             lat_fig = px.bar(
#                 df, x="type", y="latency_ms", color="type",
#                 title=f"Layer {sel} Sub‑module Latency",
#                 color_discrete_map={"Attn": "#636EFA", "MLP": "#EF553B"},
#                 height=250
#             )
#         with placeholder.container():
#             st.json(ev)
#             if lat_fig:
#                 st.plotly_chart(lat_fig, use_container_width=True)
#     else:
#         placeholder.info(f"No tensor stats for layer {sel}.")

# # ---------- Sidebar ----------
# with st.sidebar:
#     st.title("⚙️ Engine Controls")
#     prompt = st.text_area(
#         "Prompt",
#         placeholder="Type your query here...",
#         value="Why is the sky blue?",
#         height=120
#     )
#     model_path = st.text_input(
#         "GGUF Model Path",
#         value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf"
#     )
#     st.markdown("---")

#     if st.button("🚀 Start Capture", use_container_width=True, type="primary"):
#         # Reset state
#         st.session_state.latency_events.clear()
#         st.session_state.anomalies.clear()
#         st.session_state.attention_events.clear()
#         st.session_state.stats_events.clear()
#         st.session_state.generated_text = ""
#         st.session_state.console_logs.clear()
#         st.session_state.capture_done = False
#         st.session_state.step = 0

#         cmd = [
#             r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
#             "-m", model_path,
#             "-p", prompt,
#             "-n", "1"          # one token? Actually the C++ code generates up to 64 tokens; we'll ignore this param.
#         ]
#         try:
#             proc = subprocess.Popen(
#                 cmd,
#                 stdout=subprocess.PIPE,
#                 stderr=subprocess.STDOUT,
#                 text=True,
#                 bufsize=1
#             )
#             st.session_state.process = proc
#             q = queue.Queue()
#             st.session_state.line_queue = q
#             thread = threading.Thread(target=reader_thread_func, args=(proc, q), daemon=True)
#             st.session_state.reader_thread = thread
#             thread.start()
#         except FileNotFoundError:
#             st.error("Telemetry executable not found. Check the path.")

#     st.markdown("---")
#     st.subheader("Active Capture Layer")
#     st.session_state.selected_layer = st.number_input(
#         "Layer ID",
#         min_value=0,
#         max_value=99,
#         value=st.session_state.selected_layer,
#         step=1
#     )

#     total_steps = len(st.session_state.console_logs)
#     if total_steps > 0:
#         st.markdown("---")
#         st.subheader("Step Navigation")
#         col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
#         with col_btn1:
#             if st.button("−", help="Previous step"):
#                 if st.session_state.step > 0:
#                     st.session_state.step -= 1
#         with col_btn3:
#             if st.button("+", help="Next step"):
#                 if st.session_state.step < total_steps:
#                     st.session_state.step += 1
#         st.session_state.step = st.slider(
#             "Step",
#             min_value=0,
#             max_value=total_steps,
#             value=st.session_state.step,
#             step=1,
#             disabled=not st.session_state.capture_done,
#             help="Only enabled after capture finishes."
#         )

# # ---------- Main layout ----------
# st.title("🔬 LLM Core‑Graph Telemetry & Observability Suite")

# col_top1, col_top2 = st.columns([1, 1.5])
# with col_top1:
#     st.markdown("### 1. MODEL TOPOLOGY")
#     topo_placeholder = st.empty()
# with col_top2:
#     st.markdown("### 2. LIVE PACKET STREAM (scrollable)")
#     packet_placeholder = st.empty()

# st.markdown("---")
# st.markdown("### 📝 Model Output")
# output_placeholder = st.empty()
# st.markdown("---")

# st.markdown("### 3. LAYER‑BY‑LAYER FLOW CHART")
# flow_placeholder = st.empty()
# st.markdown("---")

# st.markdown("### 4. ATTENTION MATRIX VISUALIZER")
# attn_placeholder = st.empty()
# st.markdown("---")

# col_bot1, col_bot2 = st.columns([1, 1])
# with col_bot1:
#     st.markdown("### 5. RUNTIME METRICS INSPECTOR")
#     metrics_placeholder = st.empty()
# with col_bot2:
#     st.markdown("### 6. NUMERICAL ANOMALY LEDGER")
#     anomaly_placeholder = st.empty()

# if st.session_state.console_logs:
#     st.download_button(
#         "⬇️ Download full log",
#         "\n".join(st.session_state.console_logs),
#         file_name="telemetry_full.jsonl",
#         mime="text/plain"
#     )

# # ---------- Process incoming lines ----------
# if st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
#     # Read all available lines from the queue
#     while not st.session_state.line_queue.empty():
#         line = st.session_state.line_queue.get_nowait()
#         if line is None:
#             st.session_state.capture_done = True
#             st.session_state.process = None
#             break
#         st.session_state.console_logs.append(line)
#         # Process immediately to keep state updated (optional)
#         process_line(line)
#     st.session_state.step = len(st.session_state.console_logs)
# else:
#     if st.session_state.process and st.session_state.process.poll() is not None:
#         st.session_state.capture_done = True
#         st.session_state.process = None

# # If we have logs but capture is done, allow replay via step slider
# if st.session_state.console_logs and st.session_state.capture_done:
#     rebuild_state(st.session_state.step)

# # ---------- Update visualizations ----------
# topo_placeholder.code(build_topology(), language="text")
# log_text = "\n".join(st.session_state.console_logs[-200:])
# packet_placeholder.text_area("Full JSON stream", value=log_text, height=300, disabled=True)

# flow_fig = create_flow_chart(st.session_state.latency_events)
# if flow_fig:
#     flow_placeholder.plotly_chart(flow_fig, use_container_width=True)
# else:
#     flow_placeholder.info("No latency data yet.")

# show_attention(attn_placeholder)
# show_metrics(metrics_placeholder)

# if st.session_state.anomalies:
#     anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
# else:
#     anomaly_placeholder.info("No anomalies detected.")

# if st.session_state.generated_text:
#     output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
# else:
#     output_placeholder.info("Model output will appear after inference (generation event).")

# # Auto-refresh while capture is running
# if not st.session_state.capture_done and st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
#     time.sleep(0.2)
#     st.rerun()

import streamlit as st
import subprocess
import json
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
import pandas as pd
import threading
import queue
from collections import defaultdict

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
    if not clean.startswith("{"):
        return
    try:
        event = json.loads(clean)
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
    except json.JSONDecodeError:
        pass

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
    layers = sorted({ev["layer_id"] for ev in st.session_state.latency_events if ev["layer_id"] != -1})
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
        x_tokens = tokens[:n_cols] if len(tokens) >= n_cols else tokens + [f"T{i}" for i in range(len(tokens), n_cols)]
        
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
    model_path = st.text_input(
        "GGUF Model Path",
        value=r"C:\Users\KISHORE S\OneDrive\gdsc\models\qwen2.5-0.5b-instruct-q5_k_m.gguf"
    )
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

        cmd = [
            r"C:\Users\KISHORE S\OneDrive\gdsc\llama.cpp\build\bin\llama-telemetry.exe",
            "-m", model_path,
            "-p", prompt,
            "-n", "1"
        ]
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
            value=st.session_state.selected_layer if st.session_state.selected_layer in available_layers else available_layers[0]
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
    else:
        flow_placeholder.info("No latency data yet.")

    show_attention(attn_placeholder)
    show_metrics(metrics_placeholder)

    if st.session_state.anomalies:
        anomaly_placeholder.dataframe(pd.DataFrame(st.session_state.anomalies), use_container_width=True)
    else:
        anomaly_placeholder.info("No anomalies detected.")

    if st.session_state.generated_text:
        output_placeholder.markdown(f"**Model says:**\n\n{st.session_state.generated_text}")
    else:
        output_placeholder.info("Model output will appear after inference (generation event).")
else:
    flow_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    attn_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    metrics_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    anomaly_placeholder.info("Running inference... Metrics will appear once execution is complete.")
    output_placeholder.info("Running inference... Model output will appear once execution is complete.")

if not st.session_state.capture_done and st.session_state.reader_thread and st.session_state.reader_thread.is_alive():
    time.sleep(0.2)
    st.rerun()