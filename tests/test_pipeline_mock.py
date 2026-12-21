"""End-to-end with the mock backend: bench -> quality -> overhead -> replay -> report."""

import json
import shutil

import pytest

from llmbench.bench import run_bench, run_quality
from llmbench.overhead import run_overhead
from llmbench.replay import TraceError, diff_requests, load_trace, replay
from llmbench.report import MockRunError, build_report
from llmbench.runrecord import ROOT, load_config, load_requests, load_runs

pytestmark = pytest.mark.mock_e2e


def cfg(name, **over):
    c = load_config(ROOT / "configs" / f"{name}.yaml")
    c["inputs"]["limit"] = over.get("limit", 12)
    c["quality"]["limit"] = over.get("qlimit", 40)
    c["protocol"]["repetitions"] = over.get("reps", 2)
    return c


@pytest.fixture
def mock_results(tmp_results):
    for name in ("gpu_q4", "gpu_q8", "gpu_f16", "cpu_f16"):
        run_bench(cfg(name), mock=True)
    for name in ("gpu_q4", "gpu_q8", "cpu_f16"):
        run_quality(cfg(name), mock=True)
    oc = load_config(ROOT / "configs" / "overhead_cpu_q4.yaml")
    oc["overhead"]["repetitions"] = 2
    run_overhead(oc, mock=True)
    return tmp_results


def test_mock_runs_are_written_to_mock_dir_with_flag(mock_results):
    runs = load_runs(mock_results / "mock" / "runs")
    assert not (mock_results / "runs").exists() or not list((mock_results / "runs").glob("*"))
    assert runs and all(r["mock"] for r in runs)
    bench = {r["config"]["name"]: r for r in runs if r["task"] == "bench"}
    assert bench["gpu_f16"]["status"] == "did_not_fit"
    q4 = bench["gpu_q4"]
    assert len(q4["repetitions"]) == 2
    reqs = load_requests(q4)
    assert sum(r["warmup"] for r in reqs) == 2 * 3
    assert sum(not r["warmup"] for r in reqs) == 2 * 12
    for key in ("ttft_ms_p50", "ttft_ms_p95", "e2e_ms_p50", "e2e_ms_p95",
                "prefill_tps_median", "decode_tps_median"):
        assert q4["metrics"][key]["mean"] > 0
    assert q4["metrics"]["decode_tps_median"]["mean"] == pytest.approx(60, rel=0.1)
    for field in ("config", "model_file", "backend_version", "git", "hardware"):
        assert field in q4


def test_quality_run_has_ci(mock_results):
    q = [r for r in load_runs(mock_results / "mock" / "runs") if r["task"] == "quality"][0]
    m = q["metrics"]
    assert m["n_items"] == 40
    assert m["ci95_lo"] <= m["accuracy"] <= m["ci95_hi"]


def test_report_refuses_mock_dir_and_mock_runs(mock_results, tmp_path):
    with pytest.raises(MockRunError):
        build_report(mock_results / "mock")
    # a mock run copied into a non-mock folder is still refused
    fake = tmp_path / "elsewhere"
    shutil.copytree(mock_results / "mock" / "runs", fake / "runs")
    with pytest.raises(MockRunError):
        build_report(fake)


def test_report_from_run_files(mock_results, tmp_path):
    """Strip the mock flag (test only) to check the report reads numbers from the files."""
    real = tmp_path / "pretend_real"
    (real / "runs").mkdir(parents=True)
    for p in (mock_results / "mock" / "runs").glob("*"):
        if p.suffix == ".json":
            rec = json.loads(p.read_text(encoding="utf-8"))
            rec["mock"] = False
            (real / "runs" / p.name).write_text(json.dumps(rec), encoding="utf-8")
        elif p.is_file():
            shutil.copy(p, real / "runs" / p.name)
    out = build_report(real)
    summary = out["summary"].read_text(encoding="utf-8")
    assert "gpu_f16 did not fit" in summary
    assert "did_not_fit" in summary
    for chart in ("tps_vs_accuracy.png", "latency_cdf.png", "overhead.png"):
        assert (real / "charts" / chart).stat().st_size > 1000
    bullets = out["bullets"].read_text(encoding="utf-8")
    vals = out["values"]
    q4 = next(json.loads(p.read_text()) for p in (real / "runs").glob("gpu_q4-bench-*.json")
              if json.loads(p.read_text())["task"] == "bench")
    assert vals["q4_tps"]["value"] == round(q4["metrics"]["decode_tps_median"]["mean"], 1)
    assert str(vals["q4_tps"]["value"]) in bullets
    assert vals["f16_device"]["value"].startswith("CPU")
    main_bullet = next(ln for ln in bullets.splitlines() if ln.startswith("- Built"))
    assert "{" not in main_bullet


def test_bullet_keeps_placeholders_when_results_missing(tmp_results):
    run_bench(cfg("gpu_q4"), mock=True)
    real = tmp_results.parent / "only_q4"
    (real / "runs").mkdir(parents=True)
    for p in (tmp_results / "mock" / "runs").glob("*"):
        if p.suffix == ".json":
            rec = json.loads(p.read_text(encoding="utf-8"))
            rec["mock"] = False
            (real / "runs" / p.name).write_text(json.dumps(rec), encoding="utf-8")
        elif p.is_file():
            shutil.copy(p, real / "runs" / p.name)
    bullets = build_report(real)["bullets"].read_text(encoding="utf-8")
    assert "{f16_tps}" in bullets and "{q4_acc}" in bullets and "{overhead}" in bullets


def test_replay_diff(mock_results):
    runs = load_runs(mock_results / "mock" / "runs")
    src = next(r for r in runs if r["task"] == "bench" and r["config"]["name"] == "gpu_q8")
    run_path, diff_path = replay(src, cfg("cpu_f16"), mock=True)
    d = json.loads(diff_path.read_text(encoding="utf-8"))
    assert d["n_requests"] == 12
    assert d["total_e2e_s_tgt"] > d["total_e2e_s_src"]  # mock CPU is slower
    assert 0 <= d["outputs_identical"] <= 12
    assert diff_path.with_suffix(".md").read_text(encoding="utf-8").startswith("# Replay diff")
    replayed = json.loads(run_path.read_text(encoding="utf-8"))
    assert replayed["task"] == "replay" and replayed["replay_of"]["run_id"] == src["run_id"]


def test_replay_rejects_tampered_trace(mock_results):
    runs = load_runs(mock_results / "mock" / "runs")
    src = next(r for r in runs if r["task"] == "bench" and r["config"]["name"] == "gpu_q4")
    p = mock_results / "mock" / "runs" / src["requests_file"]
    lines = p.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[5])
    rec["prompt"] += " tampered"
    lines[5] = json.dumps(rec)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(TraceError):
        load_trace(src, rep=rec["rep"])


def test_diff_requests_divergence_position():
    a = [{"id": "x", "bucket": "s", "e2e_ms": 100.0, "ttft_ms": 10.0, "gen_tokens": 3,
          "output": "hello world"}]
    b = [{"id": "x", "bucket": "s", "e2e_ms": 50.0, "ttft_ms": 5.0, "gen_tokens": 3,
          "output": "hello there"}]
    d = diff_requests(a, b)
    assert d["rows"][0]["first_divergence_char"] == 6
    assert d["total_time_ratio_tgt_over_src"] == 0.5
    assert d["outputs_identical"] == 0


def test_repetition_with_system_suspend_is_discarded_and_redone(tmp_results):
    from llmbench.backends import MockBackend

    MockBackend._calls.clear()
    MockBackend._fired.clear()
    c = cfg("gpu_q4")
    c["name"] = "suspend_test"
    c["mock"]["suspend_once_at_call"] = 5
    rec = json.loads(run_bench(c, mock=True).read_text(encoding="utf-8"))
    assert rec["status"] == "ok"
    assert len(rec["repetitions"]) == 2
    assert len(rec["discarded_repetitions"]) == 1
    assert rec["discarded_repetitions"][0]["rep"] == 1
    reqs = load_requests({**rec, "_path": str(tmp_results / "mock" / "runs" / "x.json")})
    assert max(r["suspended_ms"] for r in reqs) < 1000


def test_suspend_clock_reports_no_sleep_for_a_short_block():
    from llmbench.suspend import SuspendClock

    with SuspendClock() as c:
        sum(range(10_000))
    assert not c.suspended and c.suspended_ms < 1000
