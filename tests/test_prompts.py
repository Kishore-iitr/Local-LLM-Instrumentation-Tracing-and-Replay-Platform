import json

import pytest

from llmbench.prompts import HashMismatchError, load_verified, sha256_file, verify_hash
from llmbench.runrecord import ROOT, load_config


def test_hash_check_passes_and_fails(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text('{"id": "a", "text": "hi"}\n', encoding="utf-8")
    h = sha256_file(p)
    assert load_verified(p, h) == [{"id": "a", "text": "hi"}]
    p.write_text('{"id": "a", "text": "hi!"}\n', encoding="utf-8")
    with pytest.raises(HashMismatchError):
        verify_hash(p, h)


def test_committed_inputs_match_pinned_hashes():
    cfg = load_config(ROOT / "configs" / "gpu_q4.yaml")
    prompts = load_verified(ROOT / cfg["inputs"]["prompts"], cfg["inputs"]["sha256"])
    items = load_verified(ROOT / cfg["quality"]["items"], cfg["quality"]["sha256"])
    assert len(prompts) == 100
    assert {p["bucket"] for p in prompts} == {"short", "medium", "long"}
    assert len(items) == 200
    assert all(i["answer"] in "ABCD" and len(i["choices"]) == 4 for i in items)
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
    assert manifest["prompts.jsonl"]["sha256"] == cfg["inputs"]["sha256"]


def test_config_extends_merges_base():
    cfg = load_config(ROOT / "configs" / "cpu_f16.yaml")
    assert cfg["name"] == "cpu_f16"
    assert cfg["generation"]["temperature"] == 0.0
    assert cfg["backend"]["n_gpu_layers"] == 0
    assert cfg["backend"]["ctx_size"] == 4096
