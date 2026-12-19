"""Multiple-choice prompt and automatic grader for the ARC-Challenge quality check."""

from __future__ import annotations

import re

LETTERS = ("A", "B", "C", "D")

SYSTEM = "You are a helpful assistant that answers multiple-choice science questions."


def mc_prompt(item: dict) -> str:
    opts = "\n".join(f"{k}. {item['choices'][k]}" for k in LETTERS)
    return (f"Question: {item['question']}\n{opts}\n\n"
            "Answer with the letter of the correct option only (A, B, C or D).")


_PATTERNS = [
    re.compile(r"answer\s*(?:is|:)?\s*\(?([ABCD])\b", re.IGNORECASE),
    re.compile(r"^\s*\(?([ABCD])\)?(?:[.):\s]|$)"),
    re.compile(r"\b([ABCD])\b"),
]


def extract_choice(output: str) -> str | None:
    """First answer letter in the model output, or None if there is none."""
    text = output.strip()
    for pat in _PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


def grade(output: str, answer: str) -> dict:
    pred = extract_choice(output)
    return {"pred": pred, "answer": answer, "correct": int(pred == answer),
            "parsed": pred is not None}
