"""Shared fixtures. The whole pipeline runs ONCE on a small dataset and every test reuses its outputs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

SMALL = dict(n_users=600, n_follows=3000, n_interactions=6000, n_suspicious=36, n_groups=4)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    from scripts.run_pipeline import run
    config.COMPARISON_REPEATS = 1                     # keep the test run quick
    out = tmp_path_factory.mktemp("trustgraph_out")
    res = run("dev", 42, str(out), **SMALL)
    res["out"] = out
    return res


@pytest.fixture(scope="session")
def raw(pipeline):
    return pipeline["raw"]
