"""Frozen input sets: loading and SHA-256 integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class HashMismatchError(RuntimeError):
    """The input file on disk is not the one the config was frozen against."""


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_hash(path: str | Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise HashMismatchError(
            f"{path}: SHA-256 {actual} does not match the pinned {expected}. "
            "The frozen input set changed; refusing to run."
        )
    return actual


def load_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_verified(path: str | Path, expected_sha256: str) -> list[dict]:
    verify_hash(path, expected_sha256)
    return load_jsonl(path)


def chatml(user: str, system: str = "You are a helpful assistant.") -> str:
    """Qwen2.5 chat template (ChatML), applied client-side so every backend sees the same text."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
