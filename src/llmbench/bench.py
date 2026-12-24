"""Benchmark and quality runners. Scripts in scripts/ are thin CLI wrappers around these."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from . import grader
from .backends import DidNotFitError, GenParams, make_backend
from .metrics import aggregate_reps, bootstrap_ci, summarize_requests
from .monitor import ResourceMonitor, gpu_used_mib, wait_for_free_gpu
from .prompts import chatml, load_verified
from .runrecord import base_record, resolve, run_dir, write_run
from .suspend import SUSPEND_THRESHOLD_MS, SuspendClock


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _request_record(item_id: str, bucket: str, prompt: str, params: GenParams, rep: int,
                    warmup: bool, res, t_start_unix: float) -> dict:
    d = res.to_dict()
    events = [{"t_ms": 0.0, "event": "request_start"}]
    if d["token_times_ms"]:
        events.append({"t_ms": d["token_times_ms"][0], "event": "first_token"})
    if d["prefill_ms"] is not None:
        events.append({"t_ms": round(d["prefill_ms"], 3), "event": "server_prefill_done"})
    events.append({"t_ms": round(d["e2e_ms"], 3), "event": "request_end"})
    return {
        "id": item_id, "bucket": bucket, "rep": rep, "warmup": warmup,
        "t_start_unix": round(t_start_unix, 3),
        "prompt": prompt, "prompt_sha256": text_sha(prompt),
        "params": params.__dict__,
        "events": events,
        **d,
    }


def _server_log(cfg: dict, mock: bool, rep: int) -> Path:
    d = run_dir(mock) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{cfg['name']}-rep{rep}.log"


def run_requests(cfg: dict, items: list[dict], mock: bool, rep: int, warmup_items: list[dict],
                 params: GenParams, backend=None, prepare=None) -> tuple[list[dict], dict]:
    """Start a backend, send warm-up then measured requests, stop it.

    items: [{"id", "bucket", "prompt"}] with `prompt` already chat-formatted.
    Returns (request records, resource stats).
    Raises DidNotFitError if the model cannot be loaded.
    """
    backend = backend or make_backend(cfg, mock, _server_log(cfg, mock, rep))
    if prepare:
        prepare(backend)
    limit = vram_limit(cfg)
    waited = 0.0
    if limit is not None and not mock:
        waited = wait_for_free_gpu(limit, float(cfg["protocol"].get("max_wait_s", 0)))
    mon = ResourceMonitor() if not mock else None
    backend.start()
    if mon:
        mon.attach(backend.pid)
    records = []
    try:
        for warm, batch in ((True, warmup_items), (False, items)):
            for it in batch:
                t = time.time()
                with SuspendClock() as clock:
                    res = backend.generate(it["prompt"], params)
                sim = getattr(backend, "simulated_suspend_ms", None)
                res.suspended_ms = clock.suspended_ms + (sim() if sim else 0.0)
                records.append(_request_record(it["id"], it["bucket"], it["prompt"], params,
                                               rep, warm, res, t))
    finally:
        resources = mon.stop() if mon else {"vram_peak_mib": None, "ram_peak_mib": None}
        resources["load_s"] = backend.load_s
        backend.stop()
    if limit is not None:
        if not mock:
            time.sleep(3)  # let the driver release the server's memory
            resources["vram_after_mib"] = gpu_used_mib()
            resources["gpu_wait_s"] = waited
        elif hasattr(backend, "simulated_vram_after_mib"):
            resources["vram_after_mib"] = backend.simulated_vram_after_mib()
    return records, resources


def vram_limit(cfg: dict) -> float | None:
    if cfg["backend"].get("device") != "gpu":
        return None
    return cfg.get("protocol", {}).get("max_vram_baseline_mib")


def gpu_contended(cfg: dict, resources: dict) -> bool:
    """Other programs held more VRAM than allowed before or after the repetition."""
    limit = vram_limit(cfg)
    return limit is not None and any(
        (resources.get(k) or 0) > limit for k in ("vram_baseline_mib", "vram_after_mib"))


def bench_items(cfg: dict) -> list[dict]:
    inp = cfg["inputs"]
    rows = load_verified(resolve(inp["prompts"]), inp["sha256"])
    limit = inp.get("limit")
    rows = rows[:limit] if limit else rows
    return [{"id": r["id"], "bucket": r["bucket"], "prompt": chatml(r["text"])} for r in rows]


def warmup_items(cfg: dict) -> list[dict]:
    n = int(cfg.get("protocol", {}).get("warmup", 3))
    texts = ["Hello!", "Count from one to five.", "Name a colour."]
    return [{"id": f"warmup{i}", "bucket": "warmup", "prompt": chatml(texts[i % len(texts)])}
            for i in range(n)]


def run_bench(cfg: dict, mock: bool, backend_factory=None) -> Path:
    """Run `protocol.repetitions` fresh-server repetitions of the prompt set; write one run."""
    items = bench_items(cfg)
    params = GenParams.from_cfg(cfg.get("generation", {}))
    reps = int(cfg.get("protocol", {}).get("repetitions", 3))
    version_backend = backend_factory() if backend_factory else make_backend(cfg, mock)
    record = base_record(cfg, "bench", mock, version_backend.version())
    record["inputs_sha256"] = cfg["inputs"]["sha256"]
    all_requests, rep_metrics, rep_resources = [], [], []
    max_attempts = int(cfg.get("protocol", {}).get("max_attempts_per_rep", 3))
    record["discarded_repetitions"] = []
    for rep in range(1, reps + 1):
        for attempt in range(1, max_attempts + 1):
            try:
                reqs, res = run_requests(cfg, items, mock, rep, warmup_items(cfg), params,
                                         backend=backend_factory() if backend_factory else None)
            except DidNotFitError as exc:
                record["status"] = "did_not_fit"
                record["did_not_fit_reason"] = str(exc)[-2000:]
                break
            slept = [r for r in reqs if r["suspended_ms"] > SUSPEND_THRESHOLD_MS]
            busy = gpu_contended(cfg, res)
            if not slept and not busy:
                break
            if busy:
                record["discarded_repetitions"].append({
                    "rep": rep, "attempt": attempt, "reason": "GPU memory used by other programs",
                    "vram_baseline_mib": res.get("vram_baseline_mib"),
                    "vram_after_mib": res.get("vram_after_mib"),
                    "decode_tps_median": summarize_requests(reqs)["decode_tps_median"]})
                continue
            # the machine slept during this repetition: its latencies are meaningless
            record["discarded_repetitions"].append({
                "rep": rep, "attempt": attempt, "reason": "system suspend during request",
                "requests": [r["id"] for r in slept],
                "suspended_ms": sum(r["suspended_ms"] for r in slept)})
        else:
            record["status"] = "invalid"
            record["invalid_reason"] = f"rep {rep}: disturbed in all {max_attempts} attempts"
            break
        if record["status"] != "ok":
            break
        all_requests += reqs
        m = summarize_requests(reqs)
        m.update({k: res.get(k) for k in ("vram_peak_mib", "ram_peak_mib", "load_s")})
        rep_metrics.append(m)
        rep_resources.append(res)
        failed = sum(1 for r in reqs if not r["ok"])
        if failed:
            record.setdefault("failed_requests", 0)
            record["failed_requests"] += failed
    record["repetitions"] = rep_metrics
    record["resources"] = rep_resources
    record["metrics"] = aggregate_reps(rep_metrics)
    return write_run(record, all_requests, mock)


# ---------------------------------------------------------------- quality

def quality_items(cfg: dict) -> list[dict]:
    q = cfg["quality"]
    rows = load_verified(resolve(q["items"]), q["sha256"])
    limit = q.get("limit")
    return rows[:limit] if limit else rows


def run_quality(cfg: dict, mock: bool, backend_factory=None) -> Path:
    items = quality_items(cfg)
    params = GenParams.from_cfg(cfg.get("quality", {}).get("generation", {"max_tokens": 4}))
    prompts = [{"id": it["id"], "bucket": "arc", "prompt": chatml(grader.mc_prompt(it),
                                                                  grader.SYSTEM)}
               for it in items]
    backend = backend_factory() if backend_factory else make_backend(
        cfg, mock, _server_log(cfg, mock, 0))
    record = base_record(cfg, "quality", mock, backend.version())
    record["inputs_sha256"] = cfg["quality"]["sha256"]

    def prepare(b):
        if mock:
            b.oracle = {p["prompt"]: it["answer"] for p, it in zip(prompts, items, strict=True)}

    try:
        reqs, res = run_requests(cfg, prompts, mock, 0, warmup_items(cfg), params,
                                 backend=backend, prepare=prepare)
    except DidNotFitError as exc:
        record["status"] = "did_not_fit"
        record["did_not_fit_reason"] = str(exc)[-2000:]
        return write_run(record, [], mock)
    measured = [r for r in reqs if not r["warmup"]]
    by_id = {it["id"]: it for it in items}
    for r in measured:
        r.update(grader.grade(r["output"], by_id[r["id"]]["answer"]))
    correct = [r["correct"] for r in measured]
    acc, lo, hi = bootstrap_ci(correct, seed=int(cfg.get("quality", {}).get("bootstrap_seed", 0)))
    record["metrics"] = {
        "n_items": len(measured), "accuracy": acc, "ci95_lo": lo, "ci95_hi": hi,
        "parse_rate": sum(r["parsed"] for r in measured) / len(measured),
        "bootstrap": {"n_boot": 10_000, "method": "percentile", "seed":
                      int(cfg.get("quality", {}).get("bootstrap_seed", 0))},
    }
    record["resources"] = [res]
    return write_run(record, reqs, mock)
