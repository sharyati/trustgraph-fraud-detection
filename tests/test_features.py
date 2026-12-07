import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import config
from analysis.coordination_detection import detect_coordination, evaluate_groups
from analysis.shared_target_analysis import pairwise_overlap
from analysis.synchronization import synchronized_pairs
from features.behaviour_features import compute_behaviour_features
from features.feature_pipeline import assert_no_leakage
from features.temporal_features import compute_temporal_features
from graph.graph_utils import safe_div


def test_no_leakage_columns(pipeline):
    feats = pipeline["features"]
    assert not set(feats.columns) & set(config.LEAKAGE_FIELDS)
    assert not set(config.GRAPH_ENHANCED_FEATURES) & set(config.LEAKAGE_FIELDS)
    with pytest.raises(ValueError):
        assert_no_leakage(["pagerank", "is_synthetic_suspicious"])


def test_features_finite_and_complete(pipeline, raw):
    f = pipeline["features"]
    assert len(f) == len(raw["users"]) and f.index.is_unique
    assert set(config.GRAPH_ENHANCED_FEATURES) <= set(f.columns)
    assert np.isfinite(f[config.GRAPH_ENHANCED_FEATURES].to_numpy(dtype=float)).all()


def test_zero_denominators_and_zero_activity(raw):
    u = raw["users"].copy()
    u.loc[0, ["following_count", "follower_count"]] = [0, 0]
    bf = compute_behaviour_features(u, raw["interactions"].iloc[0:0])
    assert np.isfinite(bf.to_numpy(dtype=float)).all() and bf.follower_following_ratio.iloc[0] == 0
    tf = compute_temporal_features(u, raw["interactions"].iloc[0:0])
    assert (tf.interval_cv_short == 1.0).all() and (tf.max_events_10min == 0).all()
    assert safe_div(1, 0) == 0.0 and np.allclose(safe_div([1, 2], [0, 4]), [0, 0.5])


def test_interaction_count_matches_graph(pipeline):
    I, f = pipeline["graphs"]["interaction"], pipeline["features"]
    out_w = pd.Series(dict(I.out_degree(weight="weight")))
    assert (out_w.reindex(f.index).fillna(0) == f.interaction_count).all()


def test_isolated_account_features(pipeline):
    f = pipeline["features"]
    iso = f[f.neighbour_count == 0]
    if len(iso):
        assert (iso.clustering_coefficient == 0).all() and (iso.neighbourhood_overlap == 0).all() and (iso.suspicious_neighbour_ratio == 0).all()


def test_jaccard_on_known_example():
    X = sp.csr_matrix(np.array([[1, 1, 1, 0], [1, 1, 0, 1], [0, 0, 0, 1]], dtype=np.float32))
    p = pairwise_overlap(X, min_shared=1)
    row = p[(p.a == 0) & (p.b == 1)].iloc[0]
    assert row.shared == 2 and row.jaccard == pytest.approx(2 / 4)


def test_synchronisation_windows():
    u = np.array([0, 1, 2, 0, 1]); post = np.array([0, 0, 0, 1, 1]); t = np.array([0.0, 0.5, 10.0, 100.0, 103.0])
    s = synchronized_pairs(u, post, t, 3, (1, 5, 15)).set_index(["a", "b"])
    assert s.loc[(0, 1), "synced_w1"] == 1 and s.loc[(0, 1), "synced_w5"] == 2          # post 0 within 1 min, post 1 within 5 min
    assert s.loc[(0, 2), "synced_w15"] == 1 and s.loc[(0, 2), "synced_w5"] == 0


def test_coordination_detection(pipeline, raw):
    co = pipeline["coord"]
    assert len(co["groups"]) >= 2
    ev = evaluate_groups(co["groups"], raw["ground_truth_groups"], raw["users"])
    assert ev["planted_member_recall"] > 0.5
    assert co["groups"].explanation.str.contains("accounts;").all()                    # every group is explained
    assert (co["accounts"].coordination_score.between(0, 1)).all()


def test_coordination_empty_input(raw):
    co = detect_coordination(raw["users"], raw["interactions"].iloc[0:0], pipeline_graph(raw))
    assert len(co["groups"]) == 0 and (co["accounts"].coordination_score == 0).all()


def pipeline_graph(raw):
    from graph.build_graph import build_all_graphs
    return build_all_graphs({**raw, "follows": raw["follows"].iloc[0:0], "interactions": raw["interactions"].iloc[0:0]})["social"]
