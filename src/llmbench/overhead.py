"""Tracing overhead: run the C++ telemetry tool with tracing off / timing / full.

The tool prints a final `summary` event with in-process prefill and decode times, so model
load time is excluded. Modes are interleaved per prompt (off, timing, full, off, ...) to
spread thermal and background drift evenly across modes.
"""

from __future__ import annotations

import subprocess
import time

from .events import parse_stream, summarize
from .metrics import mean_spread, safe_rate
from .prompts import chatml, load_verified
from .runrecord import base_record, resolve, write_run
from .suspend import SuspendClock

MODES = ("off", "timing", "full")


def telemetry_cmd(cfg: dict, prompt: str, mode: str) -> list[str]:
    o = cfg["overhead"]
    return [str(resolve(o["binary"])), "-m", str(resolve(cfg["model"]["file"])),
            "-p", prompt, "-n", str(o.get("n_predict", 32)), "-t", str(o.get("threads", 8)),
            "-c", str(o.get("ctx_size", 2048)), "-ngl", "0", "--trace", mode]


def run_telemetry(cmd: list[str], timeout: float = 900) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
    wall = time.perf_counter() - t0
    if out.returncode != 0:
        raise RuntimeError(f"telemetry exited {out.returncode}: {out.stderr[-1500:]}")
    return parse_stream(out.stdout.splitlines()), wall


def mock_telemetry(cfg: dict, prompt: str, mode: str) -> tuple[list[dict], float]:
    m = cfg.get("mock", {})
    factor = {"off": 1.0, "timing": m.get("timing_factor", 1.2),
              "full": m.get("full_factor", 2.0)}[mode]
    n_prompt = max(1, len(prompt) // 4)
    n_gen = int(cfg["overhead"].get("n_predict", 32))
    pre = n_prompt / m.get("prefill_tps", 200.0) * 1000 * factor
    dec = n_gen / m.get("decode_tps", 20.0) * 1000 * factor
    events = []
    if mode != "off":
        events += [{"type": "latency", "layer_id": i % 28, "layer_type": "Attn",
                    "latency_ms": 0.1, "tensor": f"attn-{i}"} for i in range(56)]
    events.append({"type": "generation", "text": "mock"})
    events.append({"type": "summary", "trace": mode, "n_prompt": n_prompt, "n_gen": n_gen,
                   "prefill_ms": pre, "decode_ms": dec, "total_ms": pre + dec})
    return events, (pre + dec) / 1000 + 0.5


def run_overhead(cfg: dict, mock: bool) -> object:
    o = cfg["overhead"]
    rows = load_verified(resolve(cfg["inputs"]["prompts"]), cfg["inputs"]["sha256"])
    ids = set(o.get("prompt_ids", []))
    rows = [r for r in rows if r["id"] in ids] if ids else rows[: o.get("n_prompts", 10)]
    modes = list(o.get("modes", MODES))
    reps = int(o.get("repetitions", 3))
    version = "mock-telemetry 0" if mock else _telemetry_version(cfg)
    record = base_record(cfg, "overhead", mock, version)
    record["inputs_sha256"] = cfg["inputs"]["sha256"]
    samples = []
    # one untimed warm-up call (file cache, CPU clocks)
    if not mock:
        run_telemetry(telemetry_cmd(cfg, chatml(rows[0]["text"]), "off"))
    for rep in range(1, reps + 1):
        for r in rows:
            prompt = chatml(r["text"])
            for mode in modes:
                for _attempt in range(3):  # redo a sample if the machine slept during it
                    with SuspendClock() as clock:
                        if mock:
                            events, wall = mock_telemetry(cfg, prompt, mode)
                        else:
                            events, wall = run_telemetry(telemetry_cmd(cfg, prompt, mode))
                    if not clock.suspended:
                        break
                    record.setdefault("discarded_samples", []).append(
                        {"id": r["id"], "rep": rep, "mode": mode,
                         "suspended_ms": clock.suspended_ms})
                else:
                    raise RuntimeError(f"system kept suspending during {r['id']} {mode}")
                s = summarize(events)
                summ = s["summary"]
                if summ is None:
                    raise RuntimeError(f"no summary event for {r['id']} mode={mode}")
                samples.append({
                    "id": r["id"], "rep": rep, "mode": mode, "wall_s": wall,
                    "n_prompt": summ["n_prompt"], "n_gen": summ["n_gen"],
                    "prefill_ms": summ["prefill_ms"], "decode_ms": summ["decode_ms"],
                    "compute_ms": summ["prefill_ms"] + summ["decode_ms"],
                    "n_events": sum(s["counts"].values()),
                    "event_counts": s["counts"],
                })
    record["metrics"] = overhead_metrics(samples, modes)
    return write_run(record, samples, mock)


def overhead_metrics(samples: list[dict], modes: list[str]) -> dict:
    """Per mode: total compute time per repetition, and % slowdown vs. `off`."""
    out: dict = {"modes": {}}
    reps = sorted({s["rep"] for s in samples})

    def per_rep(mode: str, key: str) -> list[float]:
        return [sum(s[key] for s in samples if s["mode"] == mode and s["rep"] == rp)
                for rp in reps]

    base = per_rep("off", "compute_ms") if "off" in modes else None
    for mode in modes:
        comp = per_rep(mode, "compute_ms")
        dec = per_rep(mode, "decode_ms")
        gen = per_rep(mode, "n_gen")
        entry = {
            "compute_ms_total": mean_spread(comp),
            "decode_tps": mean_spread([safe_rate(g, d) for g, d in zip(gen, dec, strict=True)]),
            "events_per_request": mean_spread(
                [s["n_events"] for s in samples if s["mode"] == mode]),
        }
        if base and mode != "off":
            entry["overhead_pct"] = mean_spread(
                [(c - b) / b * 100.0 for c, b in zip(comp, base, strict=True)])
        out["modes"][mode] = entry
    return out


def _telemetry_version(cfg: dict) -> str:
    return f"llama-telemetry built from llama.cpp {cfg['overhead'].get('llama_cpp_ref', '?')}"
