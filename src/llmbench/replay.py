"""Trace replay: re-run a recorded session against another config and diff the two."""

from __future__ import annotations

import json
from pathlib import Path

from .backends import GenParams
from .bench import gpu_contended, run_requests, text_sha, warmup_items
from .metrics import percentile
from .runrecord import RESULTS, base_record, load_requests, write_run
from .suspend import SUSPEND_THRESHOLD_MS


class TraceError(ValueError):
    pass


def load_trace(run: dict, rep: int = 1) -> list[dict]:
    """Measured requests of one repetition of a recorded run, integrity-checked."""
    reqs = [r for r in load_requests(run) if not r["warmup"] and r["rep"] == rep]
    if not reqs:
        raise TraceError(f"run {run['run_id']} has no measured requests for rep {rep}")
    for r in reqs:
        if text_sha(r["prompt"]) != r["prompt_sha256"]:
            raise TraceError(f"request {r['id']}: prompt does not match its recorded SHA-256")
    return reqs


def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def diff_requests(src: list[dict], tgt: list[dict]) -> dict:
    tgt_by_id = {r["id"]: r for r in tgt}
    rows = []
    for a in src:
        b = tgt_by_id.get(a["id"])
        if b is None:
            continue
        same = a["output"] == b["output"]
        rows.append({
            "id": a["id"], "bucket": a["bucket"],
            "e2e_ms_src": a["e2e_ms"], "e2e_ms_tgt": b["e2e_ms"],
            "e2e_delta_ms": b["e2e_ms"] - a["e2e_ms"],
            "ttft_ms_src": a["ttft_ms"], "ttft_ms_tgt": b["ttft_ms"],
            "gen_tokens_src": a["gen_tokens"], "gen_tokens_tgt": b["gen_tokens"],
            "output_identical": same,
            "first_divergence_char": None if same else common_prefix_len(a["output"],
                                                                         b["output"]),
            "output_src": a["output"], "output_tgt": b["output"],
        })
    if not rows:
        raise TraceError("no request ids in common between source and target")
    tot_a = sum(r["e2e_ms_src"] for r in rows)
    tot_b = sum(r["e2e_ms_tgt"] for r in rows)
    return {
        "n_requests": len(rows),
        "total_e2e_s_src": tot_a / 1000.0,
        "total_e2e_s_tgt": tot_b / 1000.0,
        "total_time_ratio_tgt_over_src": tot_b / tot_a if tot_a else None,
        "e2e_ms_p50_src": percentile([r["e2e_ms_src"] for r in rows], 50),
        "e2e_ms_p50_tgt": percentile([r["e2e_ms_tgt"] for r in rows], 50),
        "e2e_ms_p95_src": percentile([r["e2e_ms_src"] for r in rows], 95),
        "e2e_ms_p95_tgt": percentile([r["e2e_ms_tgt"] for r in rows], 95),
        "outputs_identical": sum(r["output_identical"] for r in rows),
        "outputs_identical_rate": sum(r["output_identical"] for r in rows) / len(rows),
        "rows": rows,
    }


def replay(source_run: dict, target_cfg: dict, mock: bool, rep: int = 1,
           backend_factory=None) -> tuple[Path, Path]:
    """Replay `source_run`'s recorded prompts/params against `target_cfg`.

    Writes a target run (task "replay") to the runs directory and a diff JSON + markdown
    to results/replays/ (results/mock/replays/ for mock).
    """
    if bool(source_run.get("mock")) != mock:
        raise TraceError("source run and replay must both be mock or both be real")
    src = load_trace(source_run, rep)
    params = GenParams(**src[0]["params"])
    items = [{"id": r["id"], "bucket": r["bucket"], "prompt": r["prompt"]} for r in src]
    backend = backend_factory() if backend_factory else None
    from .backends import make_backend
    vb = backend or make_backend(target_cfg, mock)
    record = base_record(target_cfg, "replay", mock, vb.version())
    record["replay_of"] = {"run_id": source_run["run_id"], "rep": rep}
    reqs, res = run_requests(target_cfg, items, mock, 1, warmup_items(target_cfg), params,
                             backend=backend)
    if any(r["suspended_ms"] > SUSPEND_THRESHOLD_MS for r in reqs):
        raise RuntimeError("the system slept during the replay; run it again")
    if gpu_contended(target_cfg, res):
        raise RuntimeError("other programs used too much GPU memory; run it again")
    record["resources"] = [res]
    tgt_path = write_run(record, reqs, mock)
    diff = diff_requests(src, [r for r in reqs if not r["warmup"]])
    diff.update({"source_run": source_run["run_id"], "target_run": record["run_id"],
                 "source_config": source_run["config"]["name"],
                 "target_config": target_cfg["name"], "mock": mock})
    out_dir = (RESULTS / "mock" / "replays") if mock else (RESULTS / "replays")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{source_run['config']['name']}__vs__{target_cfg['name']}"
    diff_path = out_dir / f"{stem}.json"
    diff_path.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.md").write_text(diff_markdown(diff), encoding="utf-8")
    return tgt_path, diff_path


def _f(x, nd=1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def diff_markdown(d: dict, max_rows: int = 200) -> str:
    lines = [
        f"# Replay diff: {d['source_config']} → {d['target_config']}",
        "",
        f"Source run `{d['source_run']}`, target run `{d['target_run']}`, "
        f"{d['n_requests']} requests.",
        "",
        "| | source | target |",
        "|---|---|---|",
        f"| total end-to-end time (s) | {_f(d['total_e2e_s_src'], 2)} | "
        f"{_f(d['total_e2e_s_tgt'], 2)} |",
        f"| p50 latency (ms) | {_f(d['e2e_ms_p50_src'])} | {_f(d['e2e_ms_p50_tgt'])} |",
        f"| p95 latency (ms) | {_f(d['e2e_ms_p95_src'])} | {_f(d['e2e_ms_p95_tgt'])} |",
        "",
        f"Target/source total time ratio: {_f(d['total_time_ratio_tgt_over_src'], 3)}. "
        f"Identical outputs: {d['outputs_identical']}/{d['n_requests']}.",
        "",
        "| id | bucket | src ms | tgt ms | Δ ms | identical | first diff char |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in d["rows"][:max_rows]:
        lines.append(
            f"| {r['id']} | {r['bucket']} | {_f(r['e2e_ms_src'])} | {_f(r['e2e_ms_tgt'])} | "
            f"{_f(r['e2e_delta_ms'])} | {'yes' if r['output_identical'] else 'no'} | "
            f"{'' if r['first_divergence_char'] is None else r['first_divergence_char']} |")
    return "\n".join(lines) + "\n"
