"""Parser for the C++ telemetry event stream (one JSON object per stdout line)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable

REQUIRED = {
    "latency": ("layer_id", "layer_type", "latency_ms"),
    "stats": ("layer_id", "tensor", "mean", "min", "max", "std_dev"),
    "anomaly": ("severity", "issue"),
    "attention_matrix": ("layer_id", "matrix"),
    "generation": ("text",),
    "summary": ("trace", "n_prompt", "n_gen", "prefill_ms", "decode_ms"),
}


class EventError(ValueError):
    pass


def parse_line(line: str, strict: bool = False) -> dict | None:
    """Parse one stdout line. Non-JSON lines (llama.cpp logs) return None.

    With strict=True, a JSON line with an unknown type or missing fields raises EventError;
    otherwise it returns None.
    """
    s = line.strip()
    if not s.startswith("{"):
        return None
    try:
        ev = json.loads(s)
    except json.JSONDecodeError:
        if strict:
            raise EventError(f"malformed JSON: {s[:80]}") from None
        return None
    etype = ev.get("type")
    if etype not in REQUIRED:
        if strict:
            raise EventError(f"unknown event type {etype!r}")
        return None
    missing = [k for k in REQUIRED[etype] if k not in ev]
    if missing:
        if strict:
            raise EventError(f"{etype} event missing {missing}")
        return None
    return ev


def parse_stream(lines: Iterable[str]) -> list[dict]:
    return [ev for ev in (parse_line(ln) for ln in lines) if ev is not None]


def summarize(events: list[dict]) -> dict:
    """Counts by type, total latency per (layer, sub-module), anomalies, final summary."""
    counts = Counter(ev["type"] for ev in events)
    per_layer: dict[tuple[int, str], float] = defaultdict(float)
    for ev in events:
        if ev["type"] == "latency":
            per_layer[(int(ev["layer_id"]), ev["layer_type"])] += float(ev["latency_ms"])
    summary = next((ev for ev in reversed(events) if ev["type"] == "summary"), None)
    gen = next((ev["text"] for ev in reversed(events) if ev["type"] == "generation"), None)
    return {
        "counts": dict(counts),
        "latency_by_layer": {f"{k[0]}:{k[1]}": round(v, 3) for k, v in sorted(per_layer.items())},
        "latency_total_ms": round(sum(per_layer.values()), 3),
        "anomalies": [ev for ev in events if ev["type"] == "anomaly"],
        "summary": summary,
        "generation": gen,
    }
