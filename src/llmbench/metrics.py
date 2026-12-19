"""Metric maths: percentiles, per-run summaries, spread across repetitions, bootstrap CIs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy default). None for an empty input."""
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return None
    return float(np.percentile(np.asarray(vals, dtype=float), q))


def mean(values: Iterable[float]) -> float | None:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return float(np.mean(vals)) if vals else None


def safe_rate(tokens: int | None, ms: float | None) -> float | None:
    """tokens per second from a token count and a duration in milliseconds."""
    if not tokens or not ms or ms <= 0:
        return None
    return tokens / (ms / 1000.0)


def summarize_requests(records: list[dict]) -> dict:
    """Per-run metrics from measured (non-warm-up) per-request records."""
    rec = [r for r in records if not r.get("warmup") and r.get("ok", True)]
    ttft = [r["ttft_ms"] for r in rec]
    e2e = [r["e2e_ms"] for r in rec]
    prefill = [r["prefill_tps"] for r in rec if r.get("prefill_tps")]
    decode = [r["decode_tps"] for r in rec if r.get("decode_tps")]
    gen_tokens = sum(r.get("gen_tokens", 0) for r in rec)
    decode_ms = sum(r.get("decode_ms") or 0.0 for r in rec)
    total_ms = sum(e2e)
    return {
        "n_requests": len(rec),
        "ttft_ms_p50": percentile(ttft, 50),
        "ttft_ms_p95": percentile(ttft, 95),
        "e2e_ms_p50": percentile(e2e, 50),
        "e2e_ms_p95": percentile(e2e, 95),
        "e2e_ms_mean": mean(e2e),
        "prefill_tps_median": percentile(prefill, 50),
        "decode_tps_median": percentile(decode, 50),
        "decode_tps_aggregate": safe_rate(gen_tokens, decode_ms),
        "total_gen_tokens": gen_tokens,
        "total_e2e_s": total_ms / 1000.0,
    }


def mean_spread(values: Sequence[float | None]) -> dict:
    """mean ± sample std (ddof=1) and min/max across repetitions."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    arr = np.asarray(vals)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std,
            "min": float(arr.min()), "max": float(arr.max()), "n": len(arr)}


def aggregate_reps(rep_metrics: list[dict]) -> dict:
    """Combine per-repetition metric dicts into {metric: mean_spread}."""
    if not rep_metrics:
        return {}
    keys = [k for k, v in rep_metrics[0].items() if isinstance(v, (int, float)) or v is None]
    return {k: mean_spread([m.get(k) for m in rep_metrics]) for k in keys}


def bootstrap_ci(correct: Sequence[int | bool], n_boot: int = 10_000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Accuracy and percentile-bootstrap (1-alpha) CI. Returns (acc, lo, hi) as fractions."""
    x = np.asarray(correct, dtype=float)
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one item")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = x[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap_diff(a: Sequence[int | bool], b: Sequence[int | bool], n_boot: int = 10_000,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired difference acc(a) - acc(b) on the same items, with bootstrap CI.

    Items are resampled jointly, so the CI reflects the pairing.
    """
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.shape != xb.shape or xa.size == 0:
        raise ValueError("paired_bootstrap_diff needs two equal-length, non-empty arrays")
    d = xa - xb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {
        "diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
        "n": int(d.size),
        "a_only_correct": int(((xa == 1) & (xb == 0)).sum()),
        "b_only_correct": int(((xa == 0) & (xb == 1)).sum()),
    }


def ecdf(values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, x.size + 1) / x.size
    return x, y
