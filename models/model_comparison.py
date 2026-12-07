"""Compare Isolation Forest, tabular baseline RF (no graph features) and graph-enhanced RF on the SAME held-out accounts.

We report the real numbers whichever way they fall. Because ~40 positives make a single split noisy, we also repeat the
comparison on several stratified splits and report mean +/- std.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from models.isolation_forest import fit_isolation_forest
from models.model_evaluation import best_f1_threshold, evaluate_binary, importance_table, precision_at_k
from models.random_forest import oof_probabilities, prepare, train_rf


def _fit_eval(Xtr, ytr, Xte, yte, seed, tune=False):
    model = train_rf(Xtr, ytr, seed, tune)
    thr = best_f1_threshold(ytr, oof_probabilities(Xtr, ytr, seed))
    proba = model.predict_proba(Xte)[:, 1]
    return model, proba, thr


def run_comparison(features: pd.DataFrame, labels: pd.Series, seed: int = 42, tune: bool = False,
                   n_repeats: int | None = None, anomaly: pd.DataFrame | None = None, paths=None) -> dict:
    n_repeats = config.COMPARISON_REPEATS if n_repeats is None else n_repeats
    y = labels.reindex(features.index).astype(int)
    sets = {"Tabular baseline (no graph)": config.BASELINE_FEATURES, "Graph-enhanced": config.GRAPH_ENHANCED_FEATURES}
    ids = features.index.to_numpy(dtype=object)           # plain NumPy array (pandas 3 Arrow strings confuse sklearn)
    tr, te = train_test_split(ids, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    result = {"split": {"train": list(map(str, tr)), "test": list(map(str, te))}, "models": {}, "importance": {}}
    models = {}
    for name, cols in sets.items():
        X = prepare(features, cols)
        model, proba, thr = _fit_eval(X.loc[tr], y.loc[tr], X.loc[te], y.loc[te], seed, tune)
        ev = evaluate_binary(y.loc[te], proba, thr)
        ev["at_default_0.5"] = evaluate_binary(y.loc[te], proba, 0.5, with_curves=False)
        k = int(y.loc[te].sum())
        ev["precision_at_k"] = precision_at_k(y.loc[te].to_numpy(), proba, k)
        ev["k"] = k
        result["models"][name] = ev
        models[name] = model
        result["importance"][name] = importance_table(model, X.loc[te], y.loc[te], seed).to_dict("records")
    # unsupervised baseline on the same test accounts (no training labels used at all)
    if anomaly is None:
        _, anomaly = fit_isolation_forest(features, seed=seed)
    a = anomaly.anomaly_score.loc[te]
    ev = evaluate_binary(y.loc[te], a, float(np.quantile(anomaly.anomaly_score, 1 - config.ISOLATION["contamination"])))
    ev["precision_at_k"] = precision_at_k(y.loc[te].to_numpy(), a.to_numpy(), int(y.loc[te].sum())); ev["k"] = int(y.loc[te].sum())
    result["models"]["Isolation Forest (unsupervised)"] = ev

    # repeated stratified splits -> how stable is graph vs baseline?
    rows = []
    for r in range(n_repeats):
        s = seed + 100 + r
        a_, b_ = train_test_split(ids, test_size=config.TEST_SIZE, stratify=y, random_state=s)
        for name, cols in sets.items():
            X = prepare(features, cols)
            m = train_rf(X.loc[a_], y.loc[a_], s)
            thr = best_f1_threshold(y.loc[a_], oof_probabilities(X.loc[a_], y.loc[a_], s))
            e = evaluate_binary(y.loc[b_], m.predict_proba(X.loc[b_])[:, 1], thr, with_curves=False)
            rows.append(dict(model=name, repeat=r, roc_auc=e["roc_auc"], pr_auc=e["pr_auc"], f1=e["f1"],
                             precision=e["precision"], recall=e["recall"]))
    rep = pd.DataFrame(rows)
    result["repeated"] = rep.groupby("model")[["roc_auc", "pr_auc", "f1", "precision", "recall"]].agg(["mean", "std"]).round(4)\
        .set_axis([f"{a}_{b}" for a, b in rep.groupby("model")[["roc_auc", "pr_auc", "f1", "precision", "recall"]].agg(["mean", "std"]).columns], axis=1)\
        .reset_index().to_dict("records")
    if paths is not None:
        for name, m in models.items():
            joblib.dump(m, paths.models / f"random_forest_{'graph' if 'Graph' in name else 'baseline'}.joblib")
    result["fitted"] = models
    return result
