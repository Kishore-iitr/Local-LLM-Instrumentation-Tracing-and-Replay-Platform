#  LLM Core-Graph Telemetry & Observability Suite

A powerful, interactive Streamlit-based observability suite designed to visually monitor, inspect, and analyze Large Language Model (LLM) inference processes in real-time. Built around a customized `llama.cpp` backend, this tool provides deep insights into the internal mechanics of LLM inference, layer-by-layer.

##  Features

- **Live Packet Stream**: Real-time scrolling JSON event stream of internal LLM events during inference.
- **Model Topology**: Visual summary of the loaded model architecture (parameters, quantization, layers).
- **Layer-by-Layer Flow Chart**: Interactive Plotly graphs depicting latency across different components per layer (e.g., FFN, Attention, norm blocks).
- **Attention Matrix Visualizer**: Playback-enabled graphical heatmaps representing attention mappings. 
- **Runtime Metrics Inspector**: Dive deep into memory usage, token throughput, cache states, and dynamic tensor values.
- **Numerical Anomaly Ledger**: Auto-detection and reporting of anomalies (NaNs/Infs) occurring during inference.
- **Step Navigation Playback**: Fully scrubbable timeline to step through the entire inference pass after execution finishes.

##  Architecture

1. **Custom Backend (`llama.cpp` + Telemetry)**: The project includes a modified version of `llama.cpp` augmented with telemetry hooks (`telemetry.hpp`). The backend (`llama-telemetry.exe` or `telemetry_test.exe`) emits structured JSON data representing the execution graph, latencies, and tensors at every step of token generation.
2. **Frontend UI (`app.py`)**: A Streamlit application that spawns the inference process, streams the stdout logs in real-time, and generates heavy interactive visualizations post-capture.

## Getting Started

### Prerequisites

- Python 3.8+
- [Streamlit](https://streamlit.io/)
- [Plotly](https://plotly.com/python/)
- [Pandas](https://pandas.pydata.org/)
- Make sure to have a valid GGUF model in the `models/` directory.

### Installation

1. Clone this repository:
   ```bash
   git clone <your-repository-url>
   cd gdsc
   ```

2. Install the required Python packages:
   ```bash
   pip install streamlit plotly pandas
   ```

3. Ensure the telemetry backend is built. If you need to recompile, follow the standard `llama.cpp` build instructions tailored for your system, ensuring you link `main.cpp` and `telemetry.hpp` appropriately to output `llama-telemetry.exe`.

### Running the Suite

1. Place your GGUF formatted model (e.g., `llama-2-7b.Q4_K_M.gguf`) in the `models/` directory.
2. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
3. In the UI sidebar:
   - Select your model from the dropdown.
   - Enter your prompt.
   - Click **Run Inference**.
4. **Watch it run**: The app will stream the live packets directly to the UI.
5. **Analyze**: Once inference completes, the suite will automatically parse all telemetry data and render the visual flow charts, attention matrices, and anomaly ledgers. Use the Step Navigation slider to play back the inference loop!

## 🔧 Troubleshooting

- **App Freezing / Getting Stuck**: The app has been optimized to suspend heavy Plotly rendering during active inference. If the app gets stuck, ensure that the background telemetry executable isn't hanging and that your model path is correct.
- **Missing Executable**: Ensure `llama-telemetry.exe` or `telemetry_test.exe` exists in your path or `llama.cpp/build/bin/` as referenced in `app.py`. Update the path in `app.py` if your build directory differs.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
