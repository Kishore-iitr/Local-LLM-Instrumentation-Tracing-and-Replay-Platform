"""Build the frozen benchmark inputs from pinned public datasets.

Writes:
  data/prompts.jsonl          ~100 benchmark prompts in three length buckets
  data/arc_challenge_200.jsonl 200 ARC-Challenge test items for the quality check
  data/MANIFEST.json          dataset revisions and SHA-256 of both files

The outputs are committed; configs pin their SHA-256 and every run checks it.
Run once:  uv run python scripts/prepare_data.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llmbench.prompts import sha256_file  # noqa: E402

ARC_REPO, ARC_REV = "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453"
GSM_REPO, GSM_REV = "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"
SEED = 1234

SHORT_PROMPTS = [
    "What is the capital of Japan?",
    "Name three primary colors.",
    "Translate 'good morning' into French.",
    "What is 17 times 23?",
    "Give me a synonym for 'happy'.",
    "Who wrote 'Pride and Prejudice'?",
    "What does CPU stand for?",
    "Define photosynthesis in one sentence.",
    "List the planets of the solar system.",
    "What is the boiling point of water in Fahrenheit?",
    "Write a haiku about rain.",
    "What is a prime number?",
    "Explain what an API is.",
    "How many days are in a leap year?",
    "What is the chemical symbol for gold?",
    "Suggest a name for a pet turtle.",
    "What is the square root of 144?",
    "Why is the sky blue?",
    "What language is spoken in Brazil?",
    "Give an example of a mammal that can fly.",
    "What is the opposite of 'ancient'?",
    "Explain recursion to a child.",
    "What year did World War II end?",
    "Write a Python one-liner to reverse a string.",
    "What is the largest ocean on Earth?",
    "What is machine learning?",
    "Convert 5 kilometers to miles.",
    "Who painted the Mona Lisa?",
    "What is the freezing point of water in Celsius?",
    "Name a famous physicist.",
    "What is an adjective?",
    "Describe the color green without using the word 'green'.",
    "What is the main ingredient in guacamole?",
    "How many sides does a hexagon have?",
]


def _download(repo: str, rev: str, filename: str) -> Path:
    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev))


def build_prompts(gsm_train: pd.DataFrame) -> list[dict]:
    rng = random.Random(SEED)
    idx = list(range(len(gsm_train)))
    rng.shuffle(idx)
    questions = [str(gsm_train.iloc[i]["question"]).strip() for i in idx]

    prompts = [{"id": f"s{i:03d}", "bucket": "short", "text": t}
               for i, t in enumerate(SHORT_PROMPTS)]
    for i in range(33):
        prompts.append({"id": f"m{i:03d}", "bucket": "medium",
                        "text": "Solve this problem step by step.\n\n" + questions[i]})
    pos = 33
    for i in range(33):
        block = questions[pos:pos + 8]
        pos += 8
        body = "\n\n".join(f"Problem {k + 1}: {q}" for k, q in enumerate(block))
        prompts.append({"id": f"l{i:03d}", "bucket": "long",
                        "text": "Below are several math word problems.\n\n" + body
                        + "\n\nBriefly summarise what each problem asks, one line per problem."})
    return prompts


def build_arc(arc_test: pd.DataFrame, n: int = 200) -> list[dict]:
    rows = []
    for _, r in arc_test.iterrows():
        labels = [str(x) for x in r["choices"]["label"]]
        texts = [str(x) for x in r["choices"]["text"]]
        if len(labels) != 4:
            continue  # keep the grader to exactly four options A-D
        letters = ["A", "B", "C", "D"]
        key = str(r["answerKey"])
        if key not in labels:
            continue
        rows.append({
            "id": str(r["id"]),
            "question": str(r["question"]).strip(),
            "choices": dict(zip(letters, texts, strict=True)),
            "answer": letters[labels.index(key)],
        })
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return sorted(rows[:n], key=lambda x: x["id"])


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    gsm = pd.read_parquet(_download(GSM_REPO, GSM_REV, "main/train-00000-of-00001.parquet"))
    arc = pd.read_parquet(_download(ARC_REPO, ARC_REV, "ARC-Challenge/test-00000-of-00001.parquet"))

    prompts = build_prompts(gsm)
    items = build_arc(arc)
    write_jsonl(data / "prompts.jsonl", prompts)
    write_jsonl(data / "arc_challenge_200.jsonl", items)
    manifest = {
        "prompts.jsonl": {
            "sha256": sha256_file(data / "prompts.jsonl"), "n": len(prompts),
            "source": f"hand-written short prompts + {GSM_REPO}@{GSM_REV} train questions",
            "seed": SEED,
        },
        "arc_challenge_200.jsonl": {
            "sha256": sha256_file(data / "arc_challenge_200.jsonl"), "n": len(items),
            "source": f"{ARC_REPO}@{ARC_REV} ARC-Challenge/test, 4-option items, seeded sample",
            "seed": SEED, "license": "CC-BY-SA-4.0",
        },
    }
    (data / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
