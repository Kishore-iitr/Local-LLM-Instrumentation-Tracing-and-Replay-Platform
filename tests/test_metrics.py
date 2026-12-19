import math

import numpy as np
import pytest

from llmbench.metrics import (
    aggregate_reps,
    bootstrap_ci,
    mean_spread,
    paired_bootstrap_diff,
    percentile,
    safe_rate,
    summarize_requests,
)


def test_percentile_matches_numpy_linear():
    vals = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(vals, 50) == 3.0
    assert percentile(vals, 95) == pytest.approx(np.percentile(vals, 95))
    assert percentile([], 50) is None


def test_safe_rate():
    assert safe_rate(64, 2000.0) == 32.0
    assert safe_rate(0, 100.0) is None
    assert safe_rate(10, 0.0) is None
    assert safe_rate(10, None) is None


def _req(i, e2e, warmup=False, ok=True):
    return {"warmup": warmup, "ok": ok, "ttft_ms": e2e / 10, "e2e_ms": e2e,
            "prefill_tps": 1000.0 + i, "decode_tps": 50.0 + i, "gen_tokens": 64,
            "decode_ms": 1280.0}


def test_summarize_requests_excludes_warmup_and_failures():
    recs = [_req(0, 99999.0, warmup=True)] + [_req(i, 1000.0 + 100 * i) for i in range(5)]
    recs.append(_req(9, 1.0, ok=False))
    m = summarize_requests(recs)
    assert m["n_requests"] == 5
    assert m["e2e_ms_p50"] == 1200.0
    assert m["decode_tps_median"] == 52.0
    assert m["decode_tps_aggregate"] == pytest.approx(5 * 64 / (5 * 1.28))
    assert m["total_gen_tokens"] == 320


def test_mean_spread_uses_sample_std():
    s = mean_spread([10.0, 12.0, 14.0])
    assert s["mean"] == 12.0
    assert s["std"] == pytest.approx(2.0)
    assert (s["min"], s["max"], s["n"]) == (10.0, 14.0, 3)
    assert mean_spread([None])["mean"] is None
    assert mean_spread([5.0])["std"] == 0.0


def test_aggregate_reps():
    agg = aggregate_reps([{"a": 1.0, "b": None}, {"a": 3.0, "b": None}])
    assert agg["a"]["mean"] == 2.0
    assert agg["b"]["n"] == 0


def test_bootstrap_ci_brackets_accuracy_and_is_seeded():
    x = [1] * 120 + [0] * 80
    acc, lo, hi = bootstrap_ci(x, seed=0)
    assert acc == 0.6
    assert lo < 0.6 < hi
    # normal-approximation half-width is about 1.96*sqrt(.24/200) = 0.068
    assert math.isclose(hi - lo, 2 * 0.068, abs_tol=0.02)
    assert bootstrap_ci(x, seed=0) == (acc, lo, hi)


def test_paired_diff_counts_discordant_items():
    a = [1, 1, 0, 0, 1, 1, 1, 0]
    b = [1, 0, 1, 0, 1, 0, 1, 0]
    d = paired_bootstrap_diff(a, b, seed=1)
    assert d["diff"] == pytest.approx(1 / 8)
    assert d["a_only_correct"] == 2 and d["b_only_correct"] == 1
    assert d["ci_lo"] <= d["diff"] <= d["ci_hi"]
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1])
