import pandas as pd
import pytest

import config
from analysis.risk_scoring import community_suspicion, compute_risk_scores, risk_level


def test_level_boundaries():
    assert [risk_level(s) for s in (0, 29.99, 30, 49.99, 50, 69.99, 70, 84.99, 85, 100)] == \
        ["Low", "Low", "Moderate", "Moderate", "Elevated", "Elevated", "High", "High", "Critical", "Critical"]


def test_weights_must_sum_to_one(pipeline):
    f = pipeline["features"]
    s = pd.Series(0.0, index=f.index)
    with pytest.raises(ValueError):
        compute_risk_scores(f, s, s, s, weights=dict(supervised=0.9))


def test_scores_in_range_and_configurable(pipeline):
    s = pipeline["scores"]
    assert s.risk_score.between(0, 100).all() and set(s.risk_level) <= set(config.LEVEL_ORDER)
    f = pipeline["features"]
    one = pd.Series(1.0, index=f.index)
    zero = one * 0
    with_c = compute_risk_scores(f, zero, zero, one)
    without_c = compute_risk_scores(f, zero, zero, zero)
    assert (with_c.risk_score - without_c.risk_score).round(6).eq(config.RISK_WEIGHTS["coordination"] * 100).all()   # weight is applied exactly
    only_sup = compute_risk_scores(f, one * 0, one, one * 0, weights=dict(supervised=1, anomaly=0, coordination=0, community=0, behaviour=0))
    assert only_sup.risk_score.max() == pytest.approx(100.0)


def test_community_suspicion_leave_one_out_and_singletons():
    p = pd.Series([1.0, 0.0, 0.0, 0.5], index=list("abcd")); c = pd.Series([0, 0, 0, 1], index=list("abcd"))
    cs = community_suspicion(p, c)
    assert cs["a"] == 0.0 and cs["b"] == pytest.approx(0.5) and cs["d"] == 0.0    # own score excluded; singleton -> 0


def test_every_account_has_explanation_and_action(pipeline):
    s = pipeline["scores"]
    assert s.risk_reasons.str.len().gt(0).all() and s.recommended_action.str.len().gt(0).all()
    top = s.sort_values("risk_score", ascending=False).iloc[0]
    assert top.risk_reasons != "No strong risk indicators"
    assert "automatic" not in " ".join(s.recommended_action).lower() or "no automatic" in " ".join(s.recommended_action).lower()


def test_ground_truth_not_used_as_input(pipeline):
    s = pipeline["scores"]
    assert {"eval_account_type", "eval_is_suspicious"} <= set(s.columns)
    assert s[["anomaly_score", "suspicious_probability", "coordination_score"]].corrwith(s.eval_is_suspicious).abs().max() < 1.0
