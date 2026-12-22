"""Build results/summary.md, charts and resume bullets from results/runs/ only.

Every number in the outputs is read from a run JSON (or replay diff JSON) on disk.
Mock runs are refused.
"""

from __future__ import annotations

import json
from pathlib import Path

from .metrics import ecdf, paired_bootstrap_diff
from .runrecord import load_requests, load_runs

QUANT_RANK = {"F16": 3, "Q8_0": 2, "Q4_K_M": 1}
DEVICE_ORDER = {"gpu": 0, "cpu": 1}

BULLET_TEMPLATE = (
    "Built a C++/Python LLM telemetry and trace-replay platform; benchmarked {model} at "
    "Q4/Q8/F16 on a 4 GB laptop GPU: {q4_tps} vs {f16_tps} tokens/s at {q4_acc}% vs "
    "{f16_acc}% accuracy, with {overhead}% tracing overhead."
)


class MockRunError(RuntimeError):
    pass


def _is_mock_dir(d: Path) -> bool:
    return "mock" in {p.lower() for p in d.resolve().parts}


def load_real_runs(runs_dir: Path) -> list[dict]:
    if _is_mock_dir(runs_dir):
        raise MockRunError(f"{runs_dir} is a mock results directory; refusing to report it")
    runs = load_runs(runs_dir)
    mocks = [r["run_id"] for r in runs if r.get("mock")]
    if mocks:
        raise MockRunError(f"mock runs found in {runs_dir}: {mocks[:5]}; refusing to report")
    return runs


def latest(runs: list[dict], task: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in sorted(runs, key=lambda r: r["created_utc"]):
        if r["task"] == task:
            out[r["config"]["name"]] = r
    return out


def _key(r: dict) -> tuple:
    c = r["config"]
    return (DEVICE_ORDER.get(c["backend"].get("device"), 9),
            -QUANT_RANK.get(c["model"].get("quant"), 0))


def _ms(m: dict, k: str) -> dict:
    return m.get(k) or {}


def fmt(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def fmt_ms(d: dict, nd: int = 1) -> str:
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def rel(path: str, base: Path) -> str:
    try:
        return Path(path).resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return Path(path).name


# ---------------------------------------------------------------- sections

def bench_table(bench: dict[str, dict], base: Path) -> list[str]:
    lines = [
        "| config | quant | device | status | file (MiB) | prefill tok/s | decode tok/s | "
        "TTFT p50 (ms) | TTFT p95 (ms) | e2e p50 (ms) | e2e p95 (ms) | peak VRAM (MiB) | "
        "peak RAM (MiB) | reps | run file |",
        "|" + "---|" * 15,
    ]
    for r in sorted(bench.values(), key=_key):
        c, m = r["config"], r.get("metrics", {})
        size = (r.get("model_file") or {}).get("size_mib")
        lines.append(
            f"| {c['name']} | {c['model']['quant']} | {c['backend']['device']} | {r['status']} | "
            f"{fmt(size)} | {fmt_ms(_ms(m, 'prefill_tps_median'))} | "
            f"{fmt_ms(_ms(m, 'decode_tps_median'))} | {fmt_ms(_ms(m, 'ttft_ms_p50'))} | "
            f"{fmt_ms(_ms(m, 'ttft_ms_p95'))} | {fmt_ms(_ms(m, 'e2e_ms_p50'))} | "
            f"{fmt_ms(_ms(m, 'e2e_ms_p95'))} | {fmt_ms(_ms(m, 'vram_peak_mib'), 0)} | "
            f"{fmt_ms(_ms(m, 'ram_peak_mib'), 0)} | {len(r.get('repetitions', []))} | "
            f"`{rel(r['_path'], base)}` |")
    return lines


def quality_reference(quality: dict[str, dict]) -> dict | None:
    ok = [r for r in quality.values() if r["status"] == "ok"]
    if not ok:
        return None
    return max(ok, key=lambda r: (QUANT_RANK.get(r["config"]["model"]["quant"], 0),
                                  -DEVICE_ORDER.get(r["config"]["backend"]["device"], 9)))


def paired_vs_reference(run: dict, ref: dict) -> dict | None:
    if run is ref:
        return None
    a = {x["id"]: x["correct"] for x in load_requests(run) if not x["warmup"]}
    b = {x["id"]: x["correct"] for x in load_requests(ref) if not x["warmup"]}
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    return paired_bootstrap_diff([a[i] for i in ids], [b[i] for i in ids], seed=0)


def quality_table(quality: dict[str, dict], base: Path) -> tuple[list[str], dict]:
    ref = quality_reference(quality)
    lines = [
        f"Reference for paired differences: **{ref['config']['name']}** "
        f"({ref['config']['model']['quant']}), the highest-precision variant that ran."
        if ref else "No successful quality run.",
        "",
        "| config | quant | device | status | items | accuracy (%) | 95% CI (%) | "
        "Δ vs ref (pp) | Δ 95% CI (pp) | only this right / only ref right | run file |",
        "|" + "---|" * 11,
    ]
    diffs = {}
    for r in sorted(quality.values(), key=_key):
        c, m = r["config"], r.get("metrics", {})
        if r["status"] != "ok":
            lines.append(f"| {c['name']} | {c['model']['quant']} | {c['backend']['device']} | "
                         f"{r['status']} | | | | | | | `{rel(r['_path'], base)}` |")
            continue
        d = paired_vs_reference(r, ref) if ref else None
        diffs[c["name"]] = d
        dtxt = ("reference", "", "") if d is None else (
            fmt(d["diff"] * 100), f"[{fmt(d['ci_lo'] * 100)}, {fmt(d['ci_hi'] * 100)}]",
            f"{d['a_only_correct']} / {d['b_only_correct']}")
        lines.append(
            f"| {c['name']} | {c['model']['quant']} | {c['backend']['device']} | ok | "
            f"{m['n_items']} | {fmt(m['accuracy'] * 100)} | "
            f"[{fmt(m['ci95_lo'] * 100)}, {fmt(m['ci95_hi'] * 100)}] | {dtxt[0]} | {dtxt[1]} | "
            f"{dtxt[2]} | `{rel(r['_path'], base)}` |")
    return lines, diffs


def decode_slowdown_pct(over: dict, mode: str) -> float | None:
    modes = over["metrics"]["modes"]
    off, on = (((modes.get(m) or {}).get("decode_tps") or {}).get("mean") for m in ("off", mode))
    return (off / on - 1) * 100 if off and on else None


def overhead_table(over: dict | None, base: Path) -> list[str]:
    if not over:
        return ["No overhead run."]
    lines = [
        f"Run `{rel(over['_path'], base)}`; {over['config']['overhead']['n_predict']} generated "
        f"tokens per prompt, {len(over['config']['overhead'].get('prompt_ids', []))} prompts, "
        f"{over['config']['overhead']['repetitions']} repetitions, CPU backend. Compute time is "
        "the in-process prefill + decode time from the tool's `summary` event (model load "
        "excluded).",
        "",
        "| trace mode | compute time per repetition (ms) | decode tok/s | events per request | "
        "overhead vs off (%) | decode-only slowdown (%) |",
        "|---|---|---|---|---|---|",
    ]
    for mode, e in over["metrics"]["modes"].items():
        lines.append(f"| {mode} | {fmt_ms(e['compute_ms_total'], 0)} | {fmt_ms(e['decode_tps'])} | "
                     f"{fmt_ms(e['events_per_request'], 0)} | "
                     f"{fmt_ms(e.get('overhead_pct')) if mode != 'off' else 'baseline'} | "
                     f"{fmt(decode_slowdown_pct(over, mode)) if mode != 'off' else 'baseline'} |")
    lines += ["", "Overhead is on prefill + decode compute time, so it depends on the "
              "prompt/output mix. "
              "Decode-only slowdown is the ratio of the mean decode tok/s (off / mode) minus 1."]
    return lines


def load_replays(replay_dir: Path) -> list[dict]:
    out = []
    if not replay_dir.exists():
        return out
    for p in sorted(replay_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("mock"):
            raise MockRunError(f"mock replay diff in {replay_dir}: {p.name}")
        d["_path"] = str(p)
        out.append(d)
    return out


def replay_table(replays: list[dict], base: Path) -> list[str]:
    if not replays:
        return ["No replay diffs."]
    lines = ["| source → target | requests | total s (src) | total s (tgt) | tgt/src time | "
             "p50 ms src → tgt | identical outputs | diff file |", "|" + "---|" * 8]
    for d in replays:
        lines.append(
            f"| {d['source_config']} → {d['target_config']} | {d['n_requests']} | "
            f"{fmt(d['total_e2e_s_src'], 2)} | {fmt(d['total_e2e_s_tgt'], 2)} | "
            f"{fmt(d['total_time_ratio_tgt_over_src'], 3)} | {fmt(d['e2e_ms_p50_src'])} → "
            f"{fmt(d['e2e_ms_p50_tgt'])} | {d['outputs_identical']}/{d['n_requests']} | "
            f"`{rel(d['_path'], base)}` |")
    return lines


def stability_table(bench: dict[str, dict], superseded: dict[str, dict]) -> list[str]:
    """Decode tok/s of the current runs next to an earlier session of the same configs."""
    names = [r["config"]["name"] for r in sorted(bench.values(), key=_key)
             if r["config"]["name"] in superseded]
    if not names:
        return []
    lines = ["## Session-to-session variation", "",
             "Same configs, earlier session (`results/superseded/`, kept for transparency and "
             "not used in any other table). Median decode tok/s per repetition.", "",
             "| config | earlier session | reported session |", "|---|---|---|"]
    for n in names:
        cells = [", ".join(fmt(m["decode_tps_median"]) for m in r["repetitions"])
                 for r in (superseded[n], bench[n])]
        lines.append(f"| {n} | {cells[0]} | {cells[1]} |")
    return [*lines, ""]


def run_provenance(runs: list[dict]) -> list[str]:
    """One line per (git commit, power state) group of the reported runs, with their dates."""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        pw = r.get("power") or {}
        key = (r.get("git", {}).get("commit", "")[:10], pw.get("plugged_in"), pw.get("power_plan"))
        groups.setdefault(key, []).append(r)
    out = []
    for (commit, plugged, plan), rs in sorted(groups.items(), key=lambda kv: min(
            r["created_utc"] for r in kv[1])):
        days = sorted({r["created_utc"][:10] for r in rs})
        names = ", ".join(sorted(f"{r['config']['name']} {r['task']}" for r in rs))
        power = ("power state not recorded" if plugged is None
                 else f"plugged in = {plugged}, power plan = {plan}")
        out.append(f"- Runs at git `{commit}` on {' to '.join([days[0], days[-1]][:len(days)])} "
                   f"(UTC), {power}: {names}")
    return out


def update_readme(readme: Path, summary_lines: list[str]) -> None:
    """Replace the block between the RESULTS markers with the generated summary."""
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        return
    body = "\n".join(summary_lines).replace("](charts/", "](results/charts/")
    body = body.replace("\n## ", "\n### ")
    head, tail = text.split(start)[0], text.split(end)[1]
    readme.write_text(f"{head}{start}\n{body}\n{end}{tail}", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- charts

def make_charts(bench: dict, quality: dict, over: dict | None, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    colors = {"Q4_K_M": "#2a6fdb", "Q8_0": "#e08a1e", "F16": "#3a9b5c"}
    markers = {"gpu": "o", "cpu": "s"}

    # tokens/s vs accuracy, one point per (quant, device) benchmark with that quant's accuracy
    acc = {}
    for q in quality.values():
        if q["status"] == "ok":
            acc[q["config"]["model"]["quant"]] = q["metrics"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    plotted = False
    for b in sorted(bench.values(), key=_key):
        quant, dev = b["config"]["model"]["quant"], b["config"]["backend"]["device"]
        tps = (b.get("metrics", {}).get("decode_tps_median") or {}).get("mean")
        if b["status"] != "ok" or tps is None or quant not in acc:
            continue
        a = acc[quant]
        ax.errorbar(tps, a["accuracy"] * 100,
                    yerr=[[100 * (a["accuracy"] - a["ci95_lo"])],
                          [100 * (a["ci95_hi"] - a["accuracy"])]],
                    fmt=markers.get(dev, "o"), color=colors.get(quant, "gray"), capsize=4,
                    markersize=8, label=f"{quant} ({dev})")
        plotted = True
    ax.set_xlabel("decode tokens/s (median per request, mean over repetitions)")
    ax.set_ylabel("ARC-Challenge accuracy (%), 95% bootstrap CI")
    ax.set_title("Throughput vs. accuracy by quantization")
    ax.grid(alpha=0.3)
    if plotted:
        ax.legend(fontsize=8)
    p = out_dir / "tps_vs_accuracy.png"
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    # latency CDF, pooled over repetitions
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for b in sorted(bench.values(), key=_key):
        if b["status"] != "ok":
            continue
        lat = [r["e2e_ms"] / 1000 for r in load_requests(b) if not r["warmup"] and r["ok"]]
        if not lat:
            continue
        x, y = ecdf(lat)
        dev = b["config"]["backend"]["device"]
        ax.step(x, y, where="post", color=colors.get(b["config"]["model"]["quant"], "gray"),
                linestyle="-" if dev == "gpu" else "--", label=b["config"]["name"])
    ax.set_xscale("log")
    ax.set_xlabel("end-to-end latency per request (s, log scale)")
    ax.set_ylabel("fraction of requests")
    ax.set_title("Latency CDF (all measured requests, all repetitions)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    p = out_dir / "latency_cdf.png"
    fig.tight_layout()
    fig.savefig(p, dpi=130)
    plt.close(fig)
    paths.append(p)

    if over:
        modes = [m for m in over["metrics"]["modes"] if m != "off"]
        vals = [over["metrics"]["modes"][m]["overhead_pct"] for m in modes]
        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        ax.bar(modes, [v["mean"] for v in vals], yerr=[v["std"] for v in vals], capsize=5,
               color=["#2a6fdb", "#c0392b"][: len(modes)])
        for i, v in enumerate(vals):
            ax.text(i, v["mean"] + v["std"], f"{v['mean']:.1f}%", ha="center", va="bottom")
        ax.margins(y=0.12)
        ax.set_ylabel("slowdown vs. tracing off (%)")
        ax.set_title("C++ telemetry overhead (CPU, prefill + decode)")
        ax.grid(axis="y", alpha=0.3)
        p = out_dir / "overhead.png"
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths


# ---------------------------------------------------------------- bullets

def bullet_values(bench: dict, quality: dict, over: dict | None, base: Path) -> dict:
    """Values for the resume template, each with its source. Missing -> None."""
    vals: dict[str, dict] = {}

    def put(key, value, source):
        vals[key] = {"value": value, "source": source}

    any_run = next(iter(bench.values()), None) or next(iter(quality.values()), None)
    if any_run:
        put("model", any_run["config"]["model"].get("name"), "config.model.name")

    def bench_tps(name):
        r = bench.get(name)
        if r and r["status"] == "ok":
            v = (r["metrics"].get("decode_tps_median") or {}).get("mean")
            return v, f"{rel(r['_path'], base)} → metrics.decode_tps_median.mean"
        return None, None

    v, s = bench_tps("gpu_q4")
    if v is not None:
        put("q4_tps", round(v, 1), s)
    v, s = bench_tps("gpu_f16")
    if v is not None:
        put("f16_tps", round(v, 1), s)
        put("f16_device", "GPU", "gpu_f16 status ok")
    else:
        v, s = bench_tps("cpu_f16")
        if v is not None:
            put("f16_tps", round(v, 1), s)
            put("f16_device", "CPU (F16 did not fit in VRAM)" if bench.get("gpu_f16", {}).get(
                "status") == "did_not_fit" else "CPU", "gpu_f16 status")
    for quant, key in (("Q4_K_M", "q4_acc"), ("F16", "f16_acc")):
        for q in sorted(quality.values(), key=_key):
            if q["config"]["model"]["quant"] == quant and q["status"] == "ok":
                put(key, round(q["metrics"]["accuracy"] * 100, 1),
                    f"{rel(q['_path'], base)} → metrics.accuracy")
                break
    if over:
        for mode in ("timing", "full"):
            e = over["metrics"]["modes"].get(mode)
            if e and e.get("overhead_pct"):
                put(f"overhead_{mode}", round(e["overhead_pct"]["mean"], 1),
                    f"{rel(over['_path'], base)} → metrics.modes.{mode}.overhead_pct.mean")
                slow = decode_slowdown_pct(over, mode)
                if slow is not None:
                    put(f"decode_slowdown_{mode}", round(slow, 1),
                        f"{rel(over['_path'], base)} → modes.off / modes.{mode} decode_tps.mean")
    return vals


def fill_template(template: str, vals: dict, mapping: dict[str, str]) -> str:
    """Replace {field} with vals[mapping[field]] where present; keep {field} otherwise."""
    out = template
    for field, key in mapping.items():
        if key in vals and vals[key]["value"] is not None:
            out = out.replace("{" + field + "}", str(vals[key]["value"]))
    return out


def bullets_markdown(vals: dict) -> str:
    main = fill_template(BULLET_TEMPLATE, vals, {
        "model": "model", "q4_tps": "q4_tps", "f16_tps": "f16_tps", "q4_acc": "q4_acc",
        "f16_acc": "f16_acc", "overhead": "overhead_timing"})
    lines = [
        "# Resume bullets (generated by scripts/make_report.py from results/runs/)",
        "",
        "Any `{placeholder}` left below has no result file yet.",
        "",
        "## Template, filled",
        "",
        f"- {main}",
        "",
    ]
    f16_dev = vals.get("f16_device", {}).get("value")
    if f16_dev:
        lines += [f"Note: the Q4 figure is GPU decode throughput; the F16 figure is from: "
                  f"{f16_dev}. `{{overhead}}` is the per-node timing trace (`--trace timing`); "
                  "full tracing (tensor stats + attention capture) is listed below. It covers "
                  "prefill + "
                  "decode on the CPU build; decode alone slows by {decode_slowdown_timing}%.", ""]
        lines[-2] = fill_template(lines[-2], vals, {
            "decode_slowdown_timing": "decode_slowdown_timing"})
    alt = (
        "Benchmarked {model} GGUF quantizations with a reproducible harness (pinned "
        "llama.cpp, 100-prompt SHA-256-checked set, 3 repetitions): Q4_K_M decodes at "
        "{q4_tps} tok/s on a 4 GB RTX 3050 laptop GPU; ARC-Challenge accuracy {q4_acc}% (Q4) vs "
        "{f16_acc}% (F16); per-node C++ graph timing adds {overhead_timing}% to CPU prefill + "
        "decode time "
        "({decode_slowdown_timing}% on decode alone); full tensor stats add {overhead_full}%."
    )
    alt_filled = fill_template(alt, vals, {k: k for k in (
        "model", "q4_tps", "q4_acc", "f16_acc", "overhead_timing", "overhead_full",
        "decode_slowdown_timing")})
    lines += ["## Alternative wording", "", f"- {alt_filled}", "", "## Sources", "",
              "| field | value | source |", "|---|---|---|"]
    for k, v in vals.items():
        lines.append(f"| {k} | {v['value']} | `{v['source']}` |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main entry

def build_report(results_dir: Path, readme: Path | None = None) -> dict:
    runs_dir = results_dir / "runs"
    runs = load_real_runs(runs_dir)
    if not runs:
        raise FileNotFoundError(f"no run files in {runs_dir}")
    bench = latest(runs, "bench")
    quality = latest(runs, "quality")
    overs = latest(runs, "overhead")
    over = next(iter(sorted(overs.values(), key=lambda r: r["created_utc"], reverse=True)), None)
    replays = load_replays(results_dir / "replays")

    charts = make_charts(bench, quality, over, results_dir / "charts")
    qlines, _ = quality_table(quality, results_dir)
    any_run = next(iter(bench.values()), runs[0])
    hw = any_run.get("hardware", {})
    lines = [
        "# Benchmark summary",
        "",
        "Generated by `scripts/make_report.py` from the run files in `results/runs/`. "
        "Do not edit by hand.",
        "",
        f"- Model: {any_run['config']['model'].get('id')} @ "
        f"`{any_run['config']['model'].get('revision', '')[:12]}`",
        f"- Backend: {any_run.get('backend_version', '')}",
        f"- Hardware: {hw.get('cpu')}, {hw.get('ram_total_gib')} GiB RAM, {hw.get('gpu')} "
        f"({fmt(hw.get('gpu_vram_total_mib'), 0)} MiB), driver {hw.get('gpu_driver')}",
        *run_provenance([*bench.values(), *quality.values(), *([over] if over else [])]),
        "",
        "## Latency and throughput",
        "",
        "100 prompts (34 short, 33 medium, 33 long), greedy, max 64 new tokens, 3 warm-up "
        "requests excluded, 3 repetitions with a fresh server each. Cells are mean ± sample "
        "std over repetitions of the per-repetition statistic (median for tok/s). Prefill and "
        "decode tok/s come from llama-server's `timings`; TTFT and end-to-end latency are "
        "measured client-side over the streaming HTTP response. Peak VRAM is device memory "
        "in use above the pre-start baseline (sampled at 10 Hz); peak RAM is the server's "
        "peak working set.",
        "",
        *bench_table(bench, results_dir),
        "",
    ]
    dnf = [r for r in bench.values() if r["status"] == "did_not_fit"]
    for r in dnf:
        reason = r.get("did_not_fit_reason", "").strip().splitlines()
        hint = next((ln for ln in reversed(reason) if any(
            k in ln.lower() for k in ("memory", "alloc", "failed"))), reason[-1] if reason else "")
        lines += [f"**{r['config']['name']} did not fit**: `{hint.strip()[:200]}`", ""]
    for r in sorted(bench.values(), key=_key):
        total = (r.get("hardware") or {}).get("gpu_vram_total_mib")
        peaks = [x.get("vram_peak_device_mib") for x in r.get("resources", [])
                 if x.get("vram_peak_device_mib") is not None]
        if r["status"] == "ok" and total and peaks and max(peaks) >= 0.95 * total:
            base_mib = [x.get("vram_baseline_mib") for x in r["resources"]]
            lines += [f"**{r['config']['name']} nearly fills the GPU**: device memory in use "
                      f"peaked at {max(peaks):.0f} of {total:.0f} MiB (other processes held "
                      f"{min(base_mib):.0f}–{max(base_mib):.0f} MiB before the server started). "
                      "Whether it fits depends on what else is using VRAM.", ""]
    lines += [
        "## Quality (ARC-Challenge, 200 items)",
        "",
        "Greedy, answer letter parsed from at most 4 generated tokens. CIs are percentile "
        "bootstrap (10,000 resamples); the paired difference resamples items jointly.",
        "",
        *qlines,
        "",
        "## Tracing overhead (C++ telemetry)",
        "",
        *overhead_table(over, results_dir),
        "",
        "## Replay diffs",
        "",
        *replay_table(replays, results_dir),
        "",
        *stability_table(bench, latest(load_runs(results_dir / "superseded"), "bench")),
        "## Charts",
        "",
        *[f"![{p.stem}](charts/{p.name})" for p in charts],
        "",
    ]
    (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    if readme:
        update_readme(readme, lines[4:])
    vals = bullet_values(bench, quality, over, results_dir)
    (results_dir / "resume_bullets.md").write_text(bullets_markdown(vals), encoding="utf-8")
    return {"summary": results_dir / "summary.md", "charts": charts,
            "bullets": results_dir / "resume_bullets.md", "values": vals}
