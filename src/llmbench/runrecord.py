"""Config loading and run records (one JSON per run + per-request JSONL)."""

from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import psutil
import yaml

from .prompts import sha256_file

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config; `extends: other.yaml` (relative to it) is merged underneath."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    cfg.setdefault("name", path.stem)
    return cfg


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def power_info() -> dict:
    """Mains/battery and the active Windows power plan: both change laptop throughput."""
    info: dict = {}
    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    info["plugged_in"] = bat.power_plugged if bat else None
    if os.name == "nt":
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
        info["power_plan"] = out.stdout.strip().rpartition("(")[2].rstrip(")") or None
    return info


def hardware_info() -> dict:
    info = {
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "python": platform.python_version(),
    }
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        info["gpu"] = name.decode() if isinstance(name, bytes) else name
        info["gpu_vram_total_mib"] = pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**20
        drv = pynvml.nvmlSystemGetDriverVersion()
        info["gpu_driver"] = drv.decode() if isinstance(drv, bytes) else drv
    except Exception:  # noqa: BLE001
        info["gpu"] = None
    return info


_HASH_CACHE = ROOT / "models" / ".sha256_cache.json"


def model_file_info(path: str | Path) -> dict:
    """Size and SHA-256 of the model file (cached by path, size and mtime)."""
    path = resolve(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    st = path.stat()
    key = f"{path.name}|{st.st_size}|{int(st.st_mtime)}"
    cache = {}
    if _HASH_CACHE.exists():
        cache = json.loads(_HASH_CACHE.read_text())
    if key not in cache:
        cache[key] = sha256_file(path)
        _HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _HASH_CACHE.write_text(json.dumps(cache, indent=1))
    return {"path": path.name, "exists": True, "size_bytes": st.st_size,
            "size_mib": st.st_size / 2**20, "sha256": cache[key]}


def run_dir(mock: bool) -> Path:
    d = RESULTS / "mock" / "runs" if mock else RESULTS / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def new_run_id(name: str, task: str, mock: bool) -> str:
    """`<config>-<task>-<UTC time>`, with a counter if that file already exists."""
    stem = f"{name}-{task}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    d, run_id, k = run_dir(mock), stem, 1
    while (d / f"{run_id}.json").exists():
        k += 1
        run_id = f"{stem}-{k}"
    return run_id


def base_record(cfg: dict, task: str, mock: bool, backend_version: str) -> dict:
    model = cfg.get("model", {})
    return {
        "run_id": new_run_id(cfg["name"], task, mock),
        "task": task,
        "mock": mock,
        "status": "ok",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg,
        "model_file": (
            {"path": Path(model.get("file", "mock")).name, "sha256": "mock", "size_bytes": 0,
             "size_mib": 0.0}
            if mock else model_file_info(model["file"]) if "file" in model else None
        ),
        "backend_version": backend_version,
        "git": git_info(),
        "hardware": hardware_info(),
        "power": power_info(),
        "env": {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES",) if k in os.environ},
    }


def write_run(record: dict, requests: list[dict] | None, mock: bool) -> Path:
    d = run_dir(mock)
    out = d / f"{record['run_id']}.json"
    if requests is not None:
        req_path = d / f"{record['run_id']}.requests.jsonl"
        with req_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in requests:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        record["requests_file"] = req_path.name
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_runs(directory: str | Path) -> list[dict]:
    runs = []
    for p in sorted(Path(directory).glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["_path"] = str(p)
        runs.append(rec)
    return runs


def load_requests(run: dict) -> list[dict]:
    if not run.get("requests_file"):
        return []
    p = Path(run["_path"]).parent / run["requests_file"]
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
