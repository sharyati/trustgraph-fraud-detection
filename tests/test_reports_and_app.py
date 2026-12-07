import glob
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_reports_generated_from_outputs(pipeline):
    rep = pipeline["out"] / "reports"
    for name in ("network_overview.md", "suspicious_accounts.md", "community_intelligence.md", "model_evaluation.md",
                 "business_insights.md", "data_quality_report.md", "investigation_summary.md"):
        assert (rep / name).exists() and len(Path(rep / name).read_text()) > 300
    text = (rep / "business_insights.md").read_text()
    assert text.count("**What was observed:**") >= 10
    for field in ("Supporting data", "Why it matters", "Possible interpretation", "Recommended investigation", "Limitations"):
        assert text.count(field) >= 10


def test_processed_outputs_exist(pipeline):
    p = pipeline["out"] / "data" / "processed"
    for f in ("account_features.csv", "community_results.csv", "coordination_results.csv", "account_risk_scores.csv"):
        assert (p / f).exists()


def test_app_pages_start_without_errors(pipeline, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("TRUSTGRAPH_OUTPUT", str(pipeline["out"]))
    for f in [str(ROOT / "app.py")] + sorted(glob.glob(str(ROOT / "pages" / "*.py"))):
        at = AppTest.from_file(f, default_timeout=120).run()
        assert not at.exception, (f, [e.value for e in at.exception])


def test_app_handles_missing_artefacts(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("TRUSTGRAPH_OUTPUT", str(tmp_path))                              # empty folder: nothing generated yet
    at = AppTest.from_file(str(ROOT / "pages" / "04_Network_Explorer.py"), default_timeout=60).run()
    assert not at.exception
    assert any("No results found" in e.value for e in at.error)
