import pandas as pd

import config
from data_generation.generate_dataset import generate_dataset
from data_generation.validate_dataset import DataValidationError, validate_dataset
from tests.conftest import SMALL


def test_unique_ids_and_endpoints(raw):
    u, f, i = raw["users"], raw["follows"], raw["interactions"]
    assert u.user_id.is_unique and u.username.is_unique
    ids = set(u.user_id)
    assert f.source_user_id.isin(ids).all() and f.target_user_id.isin(ids).all()
    assert i.source_user_id.isin(ids).all() and i.target_user_id.isin(ids).all()
    assert (f.source_user_id != f.target_user_id).all()


def test_all_validation_checks_pass(raw):
    checks = validate_dataset(raw, None, strict=False, verbose=False)
    assert all(c.passed for c in checks), [c.name for c in checks if not c.passed]


def test_validation_detects_problems(raw):
    bad = {k: v.copy() for k, v in raw.items()}
    bad["interactions"].loc[bad["interactions"].index[0], "interaction_type"] = "poke"
    bad["users"].loc[1, "user_id"] = bad["users"].loc[0, "user_id"]
    import pytest
    with pytest.raises(DataValidationError):
        validate_dataset(bad, None, strict=True, verbose=False)


def test_reproducible_and_seed_sensitive():
    a = generate_dataset("dev", 5, save=False, **SMALL)
    b = generate_dataset("dev", 5, save=False, **SMALL)
    c = generate_dataset("dev", 6, save=False, **SMALL)
    pd.testing.assert_frame_equal(a["interactions"], b["interactions"])
    assert not a["follows"].equals(c["follows"])


def test_population_and_ground_truth(raw):
    u, g, c = raw["users"], raw["ground_truth_groups"], raw["campaigns"]
    assert set(u.account_type) <= set(config.ACCOUNT_TYPES)
    assert 0.03 <= u.is_synthetic_suspicious.mean() <= 0.15
    assert set(g.user_id) <= set(u.loc[u.is_synthetic_suspicious == 1, "user_id"])
    assert g.group_id.nunique() >= 3 and len(c) >= 3
    assert not any(col.startswith("_") for col in u.columns)       # generator-internal columns never leak into the CSV
