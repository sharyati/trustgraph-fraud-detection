"""Evaluation helpers.

Accuracy is almost useless here (predicting "normal" for everyone is ~98% accurate), so we report precision, recall, F1,
ROC-AUC and PR-AUC (average precision) and the confusion matrix.
  * False positive  = genuine account flagged   -> wasted reviewer time, bad user experience
  * False negative  = suspicious account missed -> harm continues
  Precision and recall trade off through the decision threshold; PR-AUC summarises that trade-off for rare classes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def best_f1_threshold(y_true, proba) -> float:
    """Threshold maximising F1 (chosen on TRAINING out-of-fold scores, then applied to the untouched test set)."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))]) if len(t) else 0.5


def evaluate_binary(y_true, proba, threshold: float = 0.5, with_curves: bool = True) -> dict:
    y_true = np.asarray(y_true); proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    single = len(np.unique(y_true)) < 2
    out = dict(
        threshold=float(threshold), accuracy=float(accuracy_score(y_true, pred)),
        precision=float(precision_score(y_true, pred, zero_division=0)), recall=float(recall_score(y_true, pred, zero_division=0)),
        f1=float(f1_score(y_true, pred, zero_division=0)),
        roc_auc=float("nan") if single else float(roc_auc_score(y_true, proba)),
        pr_auc=float("nan") if single else float(average_precision_score(y_true, proba)),
        confusion_matrix=confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
        n_test=int(len(y_true)), n_positive=int(y_true.sum()))
    if with_curves and not single:
        fpr, tpr, _ = roc_curve(y_true, proba)
        pr, rc, _ = precision_recall_curve(y_true, proba)
        out["roc_curve"] = dict(fpr=fpr.round(4).tolist(), tpr=tpr.round(4).tolist())
        out["pr_curve"] = dict(precision=pr.round(4).tolist(), recall=rc.round(4).tolist())
    return out


def precision_at_k(y_true, score, k: int) -> float:
    order = np.argsort(-np.asarray(score))[:k]
    return float(np.asarray(y_true)[order].mean()) if k > 0 else 0.0


def importance_table(model, X_test: pd.DataFrame, y_test, seed: int = 42, n_repeats: int = 5) -> pd.DataFrame:
    """Impurity importance (fast, biased to high-cardinality features) + permutation importance on held-out data
    (drop in PR-AUC when a feature is shuffled). Importance is GLOBAL: it does not explain one individual prediction."""
    rf = model.named_steps["rf"]
    df = pd.DataFrame({"feature": X_test.columns, "impurity_importance": rf.feature_importances_})
    if len(np.unique(y_test)) > 1:
        pi = permutation_importance(model, X_test, y_test, scoring="average_precision", n_repeats=n_repeats, random_state=seed, n_jobs=1)
        df["permutation_importance"] = pi.importances_mean
        df["permutation_std"] = pi.importances_std
    else:
        df["permutation_importance"] = np.nan; df["permutation_std"] = np.nan
    return df.sort_values("impurity_importance", ascending=False).reset_index(drop=True)
