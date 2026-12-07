"""Combine behaviour + temporal + graph features into account_features.csv.

LEAKAGE PREVENTION
------------------
Ground-truth fields (is_synthetic_suspicious, account_type, planted group ids, campaign ids) are never merged into the
feature table. `assert_no_leakage` enforces this for every model. Why these fields would leak:
  * is_synthetic_suspicious / account_type  - they ARE the target (or a 1-to-1 recoding of it)
  * group_id / group_type / synthetic_campaign_id - exist only for planted suspicious accounts
  * interactions.campaign_id - non-empty only for planted campaign events, so it reveals the answer
A model that saw them would score ~100% and learn nothing about behaviour or network structure.
`suspicious_neighbour_ratio` is label-free: it uses the *unsupervised* Isolation Forest flag, not ground truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features.behaviour_features import compute_behaviour_features
from features.graph_features import compute_graph_features
from features.temporal_features import compute_temporal_features, hour_histogram, neighbour_timing_similarity


def assert_no_leakage(columns) -> None:
    bad = sorted(set(columns) & set(config.LEAKAGE_FIELDS))
    if bad:
        raise ValueError(f"Target leakage: forbidden columns used as features: {bad}")


def build_feature_table(raw: dict, graphs: dict, communities: pd.DataFrame, seed: int = 42, cfg: dict | None = None) -> pd.DataFrame:
    users, inter = raw["users"], raw["interactions"]
    bf = compute_behaviour_features(users, inter)
    tf = compute_temporal_features(users, inter)
    gf = compute_graph_features(users, graphs, communities, seed, cfg)

    # temporal similarity with connected accounts needs the graph -> counted as a graph feature
    idx = pd.Index(users.user_id)
    e = np.array([(a, b) for a, b in graphs["social"].edges()], dtype=object)
    if len(e):
        eu, ev = idx.get_indexer(e[:, 0]), idx.get_indexer(e[:, 1])
    else:
        eu = ev = np.array([], dtype=int)
    gf["neighbour_timing_similarity"] = neighbour_timing_similarity(len(idx), hour_histogram(idx, inter), eu, ev)
    gf["suspicious_neighbour_ratio"] = 0.0     # filled by add_suspicious_neighbour_ratio() after the Isolation Forest

    feats = bf.join(tf).join(gf)
    assert_no_leakage(feats.columns)
    return feats


def add_suspicious_neighbour_ratio(features: pd.DataFrame, social_graph, flagged_ids) -> pd.DataFrame:
    """Share of an account's neighbours flagged by the UNSUPERVISED anomaly model (no ground-truth labels involved)."""
    flagged = set(flagged_ids)
    out = {}
    for u in features.index:
        nb = list(social_graph[u]) if u in social_graph else []
        out[u] = sum(v in flagged for v in nb) / len(nb) if nb else 0.0
    features = features.copy()
    features["suspicious_neighbour_ratio"] = pd.Series(out).reindex(features.index).to_numpy()
    return features
