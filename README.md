# LLM Core-Graph Telemetry & Observability Suite

DEMO VIDEO : [LINK](https://iitracin-my.sharepoint.com/:v:/g/personal/kishore_s_ph_iitr_ac_in/IQAu9au0i-9xSoNElqTwUZUqATbrptKmEchDF-TXAyht-EY?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=eLyDkZ)

A Streamlit-based observability platform for visualizing and analyzing Large Language Model (LLM) inference in real time. Built on top of a customized `llama.cpp` backend, the suite exposes internal model execution details including layer-wise latencies, attention patterns, runtime metrics, and numerical anomalies.

## Features

- Real-time JSON event stream of internal LLM inference events
- Interactive layer-wise latency visualization
- Attention matrix playback and heatmap visualization
- Runtime metrics inspection (memory, throughput, cache states)
- Numerical anomaly detection (NaNs/Infs)
- Model topology visualization
- Step-by-step inference playback and navigation

---

## Architecture

### Backend: `llama.cpp` + Telemetry

The backend is built using a modified version of `llama.cpp` augmented with telemetry hooks. During inference, the backend emits structured JSON events containing:

- Execution graph information
- Layer timings
- Attention data
- Tensor statistics
- Runtime metrics

### Frontend: `app.py`

The Streamlit frontend:

- Launches the telemetry executable
- Streams logs in real time
- Parses telemetry packets
- Generates interactive visualizations

---

## Prerequisites

Before getting started, ensure the following are installed:

- Python 3.10+
- Git
- CMake (>= 3.20)
- C++ Compiler
  - Windows: Visual Studio Build Tools
  - Linux/macOS: GCC/G++
- Streamlit
- Plotly
- Pandas

---

## Installation

### 1. Clone this Repository

```bash
git clone https://github.com/Kishore-iitr/-Local-LLM-Instrumentation-Tracing-and-Replay-Platform.git
cd -Local-LLM-Instrumentation-Tracing-and-Replay-Platform
```

### 2. Install Python Dependencies

If `requirements.txt` is present:

```bash
pip install -r requirements.txt
```

Otherwise install manually:

```bash
pip install streamlit pandas plotly numpy
```

---

## Setting up `llama.cpp`

### 3. Clone `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp.git
```

Official Repository:

https://github.com/ggml-org/llama.cpp

---

### 4. Add the Telemetry Files

This repository already contains the telemetry source files.

Copy the telemetry folder from this repository into:

```text
llama.cpp/examples/
```

The final structure should be:

```text
llama.cpp/
└── examples/
    └── telemetry/
        ├── telemetry_main.cpp
        ├── telemetry.hpp
        └── ...
```

---

## Downloading a Model

### 5. Download a GGUF Model

You may download any compatible GGUF model from:

https://huggingface.co/models?library=gguf

Example model:

Llama 3.2 1B Instruct GGUF:

https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF

Download any quantized variant such as:

```text
Q4_K_M.gguf
```

---

### 6. Place the Model in the `models/` Directory

Create a `models` folder in the project root:

```text
project/
├── app.py
├── models/
│   └── your_model.gguf
```

Example:

```text
models/
└── Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

---

## Building `llama.cpp`

### Windows

Open **Developer Command Prompt for Visual Studio** and run:

```bash
cd llama.cpp
mkdir build
cd build

cmake ..
cmake --build . --config Release
```

The executable will be generated inside:

```text
llama.cpp/build/bin/
```

---

### Linux/macOS

```bash
cd llama.cpp
mkdir build
cd build

cmake ..
cmake --build . -j
```

---

## Expected Directory Structure

```text
project/
│
├── app.py
├── models/
│   └── model.gguf
│
├── llama.cpp/
│   ├── build/
│   │   └── bin/
│   │       └── llama-telemetry.exe
│   │
│   └── examples/
│       └── telemetry/
│           ├── telemetry_main.cpp
│           ├── telemetry.hpp
│           └── ...
```

---

## Running the Application

Launch the Streamlit app:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## Usage

1. Select a GGUF model from the sidebar.
2. Enter an input prompt.
3. Click **Run Inference**.
4. Observe the live telemetry stream.
5. Explore:
   - Layer latencies
   - Attention heatmaps
   - Runtime metrics
   - Numerical anomalies
   - Inference playback

---

## Troubleshooting

### Missing Executable

Ensure the telemetry executable exists:

```text
llama.cpp/build/bin/llama-telemetry.exe
```

If your executable is located elsewhere, update the path inside `app.py`.

### Model Not Found

Verify that the model is placed inside:

```text
models/
```

### Build Failure

Ensure that:

```bash
cmake --version
g++ --version
```

run successfully.

On Windows, install Visual Studio Build Tools with the **Desktop Development with C++** workload.

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
