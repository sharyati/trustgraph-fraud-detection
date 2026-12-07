import numpy as np
import pytest

import config
from models.isolation_forest import fit_isolation_forest
from models.model_evaluation import best_f1_threshold, evaluate_binary, precision_at_k
from models.random_forest import oof_probabilities, prepare, train_rf


def test_isolation_forest_scores(pipeline):
    f = pipeline["features"]
    _, out = fit_isolation_forest(f, seed=1)
    assert out.anomaly_score.between(0, 1).all() and len(out) == len(f)
    assert 0 < out.anomaly_flag.sum() <= int(0.06 * len(f))


def test_random_forest_train_and_predict(pipeline, raw):
    f = pipeline["features"]
    y = raw["users"].set_index("user_id").is_synthetic_suspicious.reindex(f.index)
    X = prepare(f, config.GRAPH_ENHANCED_FEATURES)
    m = train_rf(X, y, seed=1)
    p = m.predict_proba(X)[:, 1]
    assert p.shape == (len(f),) and ((p >= 0) & (p <= 1)).all()
    oof = oof_probabilities(X, y, seed=1, folds=3)
    assert evaluate_binary(y, oof, 0.5, False)["roc_auc"] > 0.8                     # out-of-fold, so this is honest


def test_leakage_is_blocked_in_models(pipeline):
    with pytest.raises(ValueError):
        prepare(pipeline["features"].assign(account_type=1), ["pagerank", "account_type"])


def test_metrics_on_known_cases():
    y = np.array([0, 0, 0, 0, 1, 1]); good = np.array([.1, .2, .1, .3, .9, .8])
    e = evaluate_binary(y, good, 0.5)
    assert e["precision"] == 1 and e["recall"] == 1 and e["roc_auc"] == 1 and e["confusion_matrix"] == [[4, 0], [0, 2]]
    assert precision_at_k(y, good, 2) == 1
    assert 0.3 < best_f1_threshold(y, good) <= 0.9
    assert np.isnan(evaluate_binary(np.zeros(5), np.random.rand(5))["roc_auc"])      # single-class test set does not crash


def test_models_compared_on_same_test_population(pipeline):
    m = pipeline["models"]
    assert set(m["models"]) == {"Tabular baseline (no graph)", "Graph-enhanced", "Isolation Forest (unsupervised)"}
    n = {v["n_test"] for v in m["models"].values()}
    assert len(n) == 1
    assert not set(m["split"]["train"]) & set(m["split"]["test"])
    assert (pipeline["out"] / "models" / "saved" / "random_forest_graph.joblib").exists()
