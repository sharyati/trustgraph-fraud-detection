"""Account risk score (0-100) = INVESTIGATION PRIORITY, not a calibrated probability of fraud.

    risk = 100 * ( w_sup * supervised + w_ano * anomaly + w_coord * coordination + w_comm * community + w_beh * behaviour )

Every component is scaled to [0, 1]:
  supervised    out-of-fold Random Forest probability (graph-enhanced model) - each account scored by a model that never saw its label
  anomaly       Isolation Forest score, robust-scaled between the population median (0) and 99th percentile (1)
  coordination  account-level score from the coordination engine (0 if no partners), divided by COORD_SATURATION=0.7 (capped at 1)
  community     LEAVE-ONE-OUT mean supervised probability of the other members of the account's community, divided by 0.4 (capped at 1)
  behaviour     mean of robust-scaled (median -> p99) selected indicators: repeated-target share, timing regularity,
                share of gaps <= 5 min, night-time share, interactions/day

Avoiding double counting: the supervised model and the anomaly model already see the behavioural features, so
`behaviour` has a small weight (0.10), and the coordination engine's outputs are NOT inputs to either model.
Weights and level cut-offs are configurable in config.py. `component_correlations` reports how correlated the signals are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _robust01(x: pd.Series, lo_q: float = 0.5, hi_q: float = 0.99) -> pd.Series:
    lo, hi = x.quantile(lo_q), x.quantile(hi_q)
    if not np.isfinite(hi - lo) or hi - lo <= 1e-12:
        return pd.Series(0.0, index=x.index)
    return ((x - lo) / (hi - lo)).clip(0, 1)


def risk_level(score: float, levels=config.RISK_LEVELS) -> str:
    for lo, hi, name in levels:
        if lo <= score < hi:
            return name
    return levels[-1][2]


def community_suspicion(proba: pd.Series, community_id: pd.Series) -> pd.Series:
    """Leave-one-out community mean probability: (sum - own) / (size - 1); 0 for singleton communities."""
    grp = proba.groupby(community_id)
    total, size = grp.transform("sum"), grp.transform("size")
    loo = (total - proba) / (size - 1).replace(0, np.nan)
    return loo.fillna(0.0)


def compute_risk_scores(features: pd.DataFrame, anomaly: pd.Series, proba: pd.Series, coordination: pd.Series,
                        weights: dict | None = None, levels=config.RISK_LEVELS) -> pd.DataFrame:
    w = {**config.RISK_WEIGHTS, **(weights or {})}
    if abs(sum(w.values()) - 1) > 1e-6:
        raise ValueError(f"Risk weights must sum to 1, got {sum(w.values()):.3f}")
    idx = features.index
    comp = pd.DataFrame(index=idx)
    comp["supervised"] = proba.reindex(idx).fillna(0.0).clip(0, 1)
    comp["anomaly"] = _robust01(anomaly.reindex(idx).fillna(0.0))
    comp["coordination"] = (coordination.reindex(idx).fillna(0.0) / config.COORD_SATURATION).clip(0, 1)
    cs = community_suspicion(comp.supervised, features["community_id"])
    comp["community"] = (cs / 0.4).clip(0, 1)
    ind = pd.DataFrame(index=idx)
    ind["repeated_target_pct"] = _robust01(features["repeated_target_pct"])
    ind["regularity"] = _robust01((1 - features["interval_cv_short"]).clip(lower=0))
    ind["short_gap_ratio"] = _robust01(features["short_gap_ratio"])
    ind["unusual_hours_pct"] = _robust01(features["unusual_hours_pct"])
    ind["avg_interactions_per_day"] = _robust01(features["avg_interactions_per_day"])
    comp["behaviour"] = ind[config.BEHAVIOUR_INDICATORS].mean(axis=1)
    score = 100 * sum(w[k] * comp[k] for k in ("supervised", "anomaly", "coordination", "community", "behaviour"))
    out = comp.add_prefix("c_")
    out["community_suspicion"] = cs
    out["risk_score"] = score.round(2)
    out["risk_level"] = out.risk_score.map(lambda s: risk_level(s, levels))
    return out


def component_correlations(components: pd.DataFrame) -> pd.DataFrame:
    return components[[c for c in components.columns if c.startswith("c_")]].corr().round(2)
