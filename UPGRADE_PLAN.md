# Upgrade plan: from telemetry demo to a reproducible inference benchmark

Branch: `benchmark-upgrade`. Written 2026-12-19, before any new code.

## 1. What the repo is today (commit `3c28610`)

Four files: `telemetry/telemetry_main.cpp` (307 lines), `telemetry/CMakeLists.txt`,
`app.py` (Streamlit, 381 lines) and `README.md`.

### Architecture

```
 Streamlit app.py ──subprocess.Popen──► llama-telemetry.exe (C++, built inside a llama.cpp tree)
        ▲                                     │ ggml cb_eval callback on every graph node
        │  queue.Queue (reader thread)        │ prints one JSON object per line to stdout
        └──────── stdout pipe ◄───────────────┘
```

### How the C++ telemetry captures timings

`telemetry_main.cpp` is a llama.cpp example program. It sets
`ctx_params.cb_eval = telemetry_callback`. ggml's scheduler calls the callback twice per
graph node: first with `ask=true` ("do you want to observe this tensor?"), the program
stores `steady_clock::now()` in a map keyed by tensor name and returns `true`; then,
after the node is computed, with `ask=false`, and the program takes the difference.
Because it answers `true` for **every** node, the scheduler has to split the graph and
synchronise after every node, so each "latency" is that node's compute plus the
synchronisation and callback cost, not its cost in a normal run. With `ask=false` the
program also copies the whole tensor back to host memory (`ggml_backend_tensor_get`)
to compute mean/min/max/std/sparsity and NaN/Inf checks. Layer ids come from parsing
tensor names (`blk.N.`, `attn_norm-N`, ...). Prompt processing is one `llama_decode`
of the whole prompt; generation is a greedy argmax loop of a hard-coded 12 tokens.

### Event format and how events reach Python

Newline-delimited JSON on stdout, one object per line, with a `type` field:

| type | fields |
|---|---|
| `latency` | `layer_id`, `layer_type` (Attn/MLP/Norm/Block), `latency_ms`, `tensor` |
| `stats` | `layer_id`, `tensor`, `mean`, `min`, `max`, `std_dev`, `variance`, `sparsity` (attention tensors only) |
| `anomaly` | `layer_id`, `severity`, `issue` (NaN / Inf / max>1000 / var>500), `tensor` |
| `attention_matrix` | `layer_id`, `head_id` (always 0), `tokens`, `matrix` (≤5×5 of `kq_soft_max`, prompt pass only) |
| `generation` | `text` |

`app.py` starts the executable with `subprocess.Popen(stdout=PIPE, stderr=STDOUT)`,
a daemon thread reads lines into a `queue.Queue` (the "thread-safe queue"), and the
Streamlit script drains the queue on each 0.2 s rerun. Lines not starting with `{`
(llama.cpp log output, which is merged in through `stderr=STDOUT`) are dropped.

### What the dashboard shows

Model topology (list of layer ids seen), the raw JSON stream, the generated text, a
stacked per-layer latency bar chart, a 5×5 attention heat map for a chosen layer,
the JSON stats for that layer, an anomaly table, a step slider that replays the logged
lines up to step N, and a download button for the whole log.

### How to build and run (as documented)

Copy `telemetry/` into `llama.cpp/examples/`, add it to llama.cpp's build, build with
CMake + MSVC, then `streamlit run app.py`.

### What is broken, untested or hard-coded

- **Hard-coded paths**: `app.py` points at `C:\Users\KISHORE S\OneDrive\gdsc\...` for both
  the executable and the model.
- **Build instructions are incomplete**: the README says `CMake.txt` (the file is
  `CMakeLists.txt`) and never says to add `add_subdirectory(telemetry)` to
  `llama.cpp/examples/CMakeLists.txt`, so following it does not build the tool. The
  CMake file links `llama-common`, a target name that does not exist in every
  llama.cpp version. No llama.cpp version is pinned.
- **`-n` is ignored**: the app passes `-n 1` but the program always generates 12 tokens.
- `strlen` is used without `<cstring>` (compiles only by accident on some toolchains).
- The variance divides by all `n` elements even when NaN/Inf were skipped.
- The comment says "up to 10x10" attention capture; the code captures 5×5.
- No end-to-end timing at all: there is no time-to-first-token, tokens/s, prefill/decode
  split, memory, or anything comparable across models or quantizations.
- The "replay" is replaying stdout lines inside one session; nothing can be recorded and
  re-run against another model or configuration.
- No tests, no `requirements.txt`/`pyproject.toml`, no LICENSE file (the README cites MIT),
  no linting, no results.

## 2. Plan

Keep the C++ tool, make it build out-of-tree with CMake against a pinned llama.cpp, and
add a Python benchmarking package around it.

**Backend choice.** Benchmarks use the official llama.cpp release binaries pinned to
build **b13520** (`llama-server`, CUDA 12.4 build for GPU offload, CPU build for CPU-only).
Reason: there is no CUDA toolkit on this laptop, so building llama-cpp-python or llama.cpp
with CUDA is not possible without a large install; the release zips ship the CUDA runtime.
`llama-server` streams tokens and returns server-side `timings` (prompt and generation ms),
which gives prefill and decode tokens/s separately. The C++ telemetry tool is built from
the b13520 source, CPU backend, with CMake + MSVC, and is used for the tracing-overhead
experiment.

**Model.** `Qwen/Qwen2.5-1.5B-Instruct-GGUF` at revision `91cad511...`: Q4_K_M, Q8_0, F16.
(Qwen3 has a thinking mode that complicates greedy, fixed-length benchmarking.)

**Steps**

1. `pyproject.toml` (uv, Python 3.12), package `src/llmbench/`:
   `prompts` (load + SHA-256 check), `metrics` (percentiles, mean ± spread, bootstrap),
   `backends` (llama-server client + `MockBackend`), `monitor` (peak VRAM via NVML,
   peak RAM via the server process's peak working set), `runrecord` (git commit, file hash,
   hardware, backend version), `events` (telemetry event parser, moved out of `app.py`),
   `grader`, `replay`, `report`.
2. `scripts/run_bench.py` + `configs/*.yaml`: ~100 fixed prompts (short/medium/long),
   greedy, seed, fixed `max_tokens`, warm-up requests excluded, 3 repetitions, per-request
   JSONL + one run JSON. F16 on GPU is attempted; a failed load is recorded as
   `"status": "did_not_fit"`.
3. `scripts/run_quality.py`: 200 ARC-Challenge test items (pinned dataset revision),
   letter grader, accuracy with bootstrap 95% CI, paired difference vs. the
   highest-precision variant that fits.
4. Telemetry overhead: add `--trace off|timing|full` handling and a final `summary`
   event (prefill/decode ms) to `telemetry_main.cpp`; `scripts/run_overhead.py` runs
   the same prompts with tracing off and on and reports the slowdown in percent.
5. `scripts/replay.py`: take a recorded per-request JSONL, re-run it against another
   config, write a side-by-side diff (per-request latency, total time, output match).
6. `scripts/make_report.py`: `results/summary.md`, charts, `results/resume_bullets.md`
   from `results/runs/` only; refuses mock runs.
7. Dashboard: `pages/1_Benchmarks.py`, `pages/2_Replay_diff.py`; remove hard-coded paths.
8. `--mock` everywhere, pytest suite, ruff, README.
9. Real runs on the laptop, report, commit. No push.
