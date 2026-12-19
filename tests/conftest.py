import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def tmp_results(tmp_path, monkeypatch):
    """Redirect every results write into a temporary folder."""
    import llmbench.replay as rp
    import llmbench.runrecord as rr

    monkeypatch.setattr(rr, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(rp, "RESULTS", tmp_path / "results")
    return tmp_path / "results"
