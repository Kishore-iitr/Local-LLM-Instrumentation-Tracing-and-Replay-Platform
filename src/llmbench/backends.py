"""Inference backends: a pinned llama.cpp `llama-server` process, and a scripted mock.

Both return the same GenerationResult, so every script runs unchanged with `--mock`.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from .metrics import safe_rate
from .runrecord import resolve


class DidNotFitError(RuntimeError):
    """The model could not be loaded with the requested placement (e.g. out of VRAM)."""


@dataclass
class GenParams:
    max_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 1
    seed: int = 42
    ignore_eos: bool = False

    @classmethod
    def from_cfg(cls, cfg: dict) -> GenParams:
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})


@dataclass
class GenerationResult:
    output: str
    prompt_tokens: int
    gen_tokens: int
    ttft_ms: float          # client-side: request sent -> first streamed token
    e2e_ms: float           # client-side: request sent -> stream closed
    prefill_ms: float | None  # server-side prompt processing time
    decode_ms: float | None   # server-side generation time
    token_times_ms: list[float] = field(default_factory=list)  # arrival offsets per chunk
    finish_reason: str = ""
    ok: bool = True
    error: str = ""
    suspended_ms: float = 0.0  # system sleep inside this request (set by the runner)

    @property
    def prefill_tps(self) -> float | None:
        return safe_rate(self.prompt_tokens, self.prefill_ms)

    @property
    def decode_tps(self) -> float | None:
        return safe_rate(self.gen_tokens, self.decode_ms)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["prefill_tps"] = self.prefill_tps
        d["decode_tps"] = self.decode_tps
        return d


# ---------------------------------------------------------------- llama-server

OOM_MARKERS = ("out of memory", "failed to allocate", "unable to allocate",
               "cudamalloc failed", "failed to load model", "error loading model")


class LlamaServerBackend:
    """Starts one `llama-server` per run, single slot, no prompt cache reuse."""

    def __init__(self, cfg: dict, log_path: Path | None = None):
        b = cfg["backend"]
        self.binary = resolve(b["binary"])
        self.model = resolve(cfg["model"]["file"])
        self.port = int(b.get("port", 8089))
        self.args = [
            str(self.binary), "-m", str(self.model),
            "--host", "127.0.0.1", "--port", str(self.port),
            "-c", str(b.get("ctx_size", 4096)),
            "-ngl", str(b.get("n_gpu_layers", 0)),
            "-t", str(b.get("threads", 8)),
            "--parallel", "1",
            "--seed", str(cfg.get("generation", {}).get("seed", 42)),
        ] + [str(a) for a in b.get("extra_args", [])]
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self._log_fh = None
        self.load_s: float | None = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def version(self) -> str:
        out = subprocess.run([str(self.binary), "--version"], capture_output=True, text=True,
                             timeout=60)
        text = (out.stdout + out.stderr).strip()
        lines = [ln for ln in text.splitlines() if "version" in ln.lower() or "built" in ln.lower()]
        return " | ".join(lines) if lines else text[-300:]

    def _log_tail(self, n: int = 40) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])

    def start(self, timeout_s: float = 300) -> None:
        if not self.binary.exists():
            raise FileNotFoundError(f"llama-server not found: {self.binary} "
                                    "(run scripts/fetch_assets.py)")
        if not self.model.exists():
            raise FileNotFoundError(f"model not found: {self.model}")
        self._log_fh = open(self.log_path, "w", encoding="utf-8") if self.log_path else None  # noqa: SIM115
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.args, stdout=self._log_fh or subprocess.DEVNULL,
                                     stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{self.port}/health"
        while time.perf_counter() - t0 < timeout_s:
            if self.proc.poll() is not None:
                self._close_log()
                tail = self._log_tail()
                if any(m in tail.lower() for m in OOM_MARKERS):
                    raise DidNotFitError(tail)
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}:\n{tail}")
            try:
                if requests.get(url, timeout=1).status_code == 200:
                    self.load_s = time.perf_counter() - t0
                    return
            except requests.RequestException:
                pass
            time.sleep(0.25)
        self.stop()
        raise TimeoutError("llama-server did not become healthy")

    def _close_log(self) -> None:
        if self._log_fh:
            self._log_fh.close()
            self._log_fh = None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self._close_log()

    def generate(self, prompt: str, p: GenParams) -> GenerationResult:
        body = {
            "prompt": prompt, "n_predict": p.max_tokens, "temperature": p.temperature,
            "top_k": p.top_k, "seed": p.seed, "ignore_eos": p.ignore_eos,
            "cache_prompt": False, "stream": True,
        }
        url = f"http://127.0.0.1:{self.port}/completion"
        pieces: list[str] = []
        times: list[float] = []
        final: dict = {}
        t0 = time.perf_counter()
        try:
            with requests.post(url, json=body, stream=True, timeout=600) as resp:
                resp.raise_for_status()
                for raw in resp.iter_lines():
                    if not raw or not raw.startswith(b"data: "):
                        continue
                    chunk = json.loads(raw[6:])
                    now = (time.perf_counter() - t0) * 1000.0
                    if chunk.get("content"):
                        pieces.append(chunk["content"])
                        times.append(now)
                    if chunk.get("stop"):
                        final = chunk
        except (requests.RequestException, ValueError) as exc:
            e2e = (time.perf_counter() - t0) * 1000.0
            return GenerationResult("", 0, 0, e2e, e2e, None, None, ok=False, error=str(exc))
        e2e = (time.perf_counter() - t0) * 1000.0
        tm = final.get("timings", {})
        return GenerationResult(
            output="".join(pieces),
            prompt_tokens=int(tm.get("prompt_n", final.get("tokens_evaluated", 0)) or 0),
            gen_tokens=int(tm.get("predicted_n", final.get("tokens_predicted", 0)) or 0),
            ttft_ms=times[0] if times else e2e,
            e2e_ms=e2e,
            prefill_ms=tm.get("prompt_ms"),
            decode_ms=tm.get("predicted_ms"),
            token_times_ms=[round(t, 3) for t in times],
            finish_reason=str(final.get("stop_type", "")),
        )


# ---------------------------------------------------------------- mock

class MockBackend:
    """Fake model with scripted timings. No sleeping, no GPU, deterministic.

    Timings come from `mock:` in the config: prefill_tps, decode_tps, jitter (fraction),
    accuracy (probability of answering a multiple-choice item correctly), and optional
    fail_load (simulate a model that does not fit).
    """

    def __init__(self, cfg: dict, log_path: Path | None = None):
        self.cfg = cfg
        m = cfg.get("mock", {})
        self.prefill_tps = float(m.get("prefill_tps", 800.0))
        self.decode_tps = float(m.get("decode_tps", 40.0))
        self.jitter = float(m.get("jitter", 0.05))
        self.accuracy = float(m.get("accuracy", 0.6))
        self.fail_load = bool(m.get("fail_load", False))
        # mock only: report a simulated system sleep on this call number (once per process)
        self.suspend_at = m.get("suspend_once_at_call")
        self.tag = f"{cfg['model'].get('quant', '')}-{cfg['backend'].get('device', '')}"
        self.pid = None
        self.load_s: float | None = None
        self.oracle: dict[str, str] = {}  # prompt -> correct letter, set by the quality runner

    def version(self) -> str:
        return "mock-backend 0"

    def start(self) -> None:
        if self.fail_load:
            raise DidNotFitError("mock: simulated out of memory while loading the model")
        self.load_s = 0.0

    def stop(self) -> None:
        pass

    def _rng(self, prompt: str, salt: str = "") -> random.Random:
        h = hashlib.sha256((self.tag + salt + prompt).encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    _calls: dict[str, int] = {}
    _fired: set[str] = set()

    def simulated_suspend_ms(self) -> float:
        key = self.cfg["name"]
        MockBackend._calls[key] = MockBackend._calls.get(key, 0) + 1
        if (self.suspend_at is not None and key not in MockBackend._fired
                and MockBackend._calls[key] == int(self.suspend_at)):
            MockBackend._fired.add(key)
            return 3_600_000.0
        return 0.0

    def generate(self, prompt: str, p: GenParams) -> GenerationResult:
        rng = self._rng(prompt)
        prompt_tokens = max(1, len(prompt) // 4)
        if "Answer with the letter" in prompt:
            answer = _mock_mc_answer(self.oracle.get(prompt), self.accuracy,
                                     self._rng(prompt, "mc"))
            text, n_gen = answer, 1
        else:
            n_gen = p.max_tokens
            # quantisation-independent words, plus a tag-dependent tail so replay diffs differ
            base = random.Random(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
            words = [base.choice(["alpha", "beta", "gamma", "delta", "token", "model"])
                     for _ in range(n_gen)]
            if rng.random() < 0.3:
                words[-1] = self.tag.lower()
            text = " ".join(words)
        j = lambda: 1.0 + rng.uniform(-self.jitter, self.jitter)  # noqa: E731
        prefill_ms = prompt_tokens / self.prefill_tps * 1000.0 * j()
        step = 1000.0 / self.decode_tps
        times, t = [], prefill_ms
        for _ in range(n_gen):
            t += step * j()
            times.append(round(t, 3))
        decode_ms = times[-1] - prefill_ms
        return GenerationResult(
            output=text, prompt_tokens=prompt_tokens, gen_tokens=n_gen,
            ttft_ms=times[0], e2e_ms=times[-1] + 0.5, prefill_ms=prefill_ms,
            decode_ms=decode_ms, token_times_ms=times, finish_reason="limit",
        )


def _mock_mc_answer(key: str | None, accuracy: float, rng: random.Random) -> str:
    letters = ["A", "B", "C", "D"]
    if key and rng.random() < accuracy:
        return f"{key}"
    return rng.choice([x for x in letters if x != key] if key else letters)


def make_backend(cfg: dict, mock: bool, log_path: Path | None = None):
    if mock:
        return MockBackend(cfg, log_path)
    kind = cfg["backend"].get("kind", "llama_server")
    if kind != "llama_server":
        raise ValueError(f"unknown backend kind {kind!r}")
    return LlamaServerBackend(cfg, log_path)
