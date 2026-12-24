"""Download every pinned external asset and check its SHA-256.

  uv run python scripts/fetch_assets.py            # models + llama.cpp b13520 binaries + source

Assets (all free):
  models/        Qwen2.5-1.5B-Instruct GGUF Q4_K_M, Q8_0, F16 at a pinned HF revision
  third_party/   llama.cpp b13520 Windows release zips (CUDA 12.4 + its runtime DLLs, CPU),
                 and the b13520 source tarball for building the C++ telemetry tool
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import _common  # noqa: F401

from llmbench.prompts import sha256_file

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9"
GH = "https://github.com/ggml-org/llama.cpp/releases/download/b13520"

MODELS = {
    "qwen2.5-1.5b-instruct-q4_k_m.gguf":
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    "qwen2.5-1.5b-instruct-q8_0.gguf":
        "d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8",
    "qwen2.5-1.5b-instruct-fp16.gguf":
        "fc89e330deb3fd8fa560f1c0f35a1e2b8da96d59e13445559ed190307a6f5649",
}
# (url, sha256, unpack into third_party/<dir> or None)
LLAMA = [
    (f"{GH}/llama-b13520-bin-win-cuda-12.4-x64.zip",
     "e5cf90f168c26d78903d57de1842e766ff2848f986ecd94353d03761d4dd05f5", "llama-b13520-cuda12.4"),
    (f"{GH}/cudart-llama-bin-win-cuda-12.4-x64.zip",
     "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6", "llama-b13520-cuda12.4"),
    (f"{GH}/llama-b13520-bin-win-cpu-x64.zip",
     "b6725c483c63f6250de49a08eda64c672fdc040c9f6fbbb1bd6cfff0c9a8448a", "llama-b13520-cpu"),
    ("https://github.com/ggml-org/llama.cpp/archive/refs/tags/b13520.tar.gz",
     "699392d8958609497a533f80c511cb2525cddccc9d1d81e48b7cc4b8edaadb9a", "."),
]


def fetch(url: str, dest: Path, sha: str) -> None:
    if dest.exists() and sha256_file(dest) == sha:
        print("ok  ", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("get ", url)
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - pinned https URLs
    got = sha256_file(dest)
    if got != sha:
        dest.unlink()
        raise SystemExit(f"SHA-256 mismatch for {dest.name}: {got} != {sha}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    if not a.skip_models:
        for name, sha in MODELS.items():
            fetch(f"{HF}/{name}", ROOT / "models" / name, sha)
    tp = ROOT / "third_party"
    for url, sha, target in LLAMA:
        dest = tp / "dl" / url.rsplit("/", 1)[1]
        fetch(url, dest, sha)
        out = tp / target
        if dest.suffix == ".zip":
            with zipfile.ZipFile(dest) as z:
                z.extractall(out)
        else:
            with tarfile.open(dest) as t:
                t.extractall(out, filter="data")
    print("done; llama.cpp source is in third_party/llama.cpp-b13520")


if __name__ == "__main__":
    main()
