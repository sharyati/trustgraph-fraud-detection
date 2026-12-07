"""MODEL 2 / 3 / 4 - Random Forest classifier (supervised: normal vs suspicious).

* Class imbalance is handled with `class_weight="balanced_subsample"` (re-weights the rare class inside every tree).
  We deliberately do NOT use SMOTE: our features are heavy-tailed counts, ratios and graph metrics; synthetic
  interpolated points between two accounts have no real-world meaning and can blur the very structure we want to learn.
* Train/test split is *account-level* and stratified; out-of-fold (OOF) probabilities give every account an honest score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

import config
from features.feature_pipeline import assert_no_leakage


def build_rf(seed: int = 42, **params) -> Pipeline:
    p = {**config.RANDOM_FOREST, **params}
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("rf", RandomForestClassifier(random_state=seed, n_jobs=-1, **p))])


def prepare(features: pd.DataFrame, columns) -> pd.DataFrame:
    cols = list(columns)
    assert_no_leakage(cols)
    return features[cols].replace([np.inf, -np.inf], np.nan)


def train_rf(X: pd.DataFrame, y, seed: int = 42, tune: bool = False) -> Pipeline:
    """Fit a Random Forest. tune=True runs a small grid search scored by average precision (PR-AUC)."""
    if tune:
        grid = {"rf__min_samples_leaf": [1, 2, 5], "rf__max_depth": [None, 12], "rf__n_estimators": [200, 400]}
        cv = StratifiedKFold(3, shuffle=True, random_state=seed)
        gs = GridSearchCV(build_rf(seed), grid, scoring="average_precision", cv=cv, n_jobs=1)
        gs.fit(X, y)
        return gs.best_estimator_
    return build_rf(seed).fit(X, y)


def oof_probabilities(X: pd.DataFrame, y, seed: int = 42, folds: int = config.CV_FOLDS) -> np.ndarray:
    """Out-of-fold probability for every account: each score comes from a model that never saw that account's label."""
    y = np.asarray(y)
    folds = int(min(folds, max(2, y.sum()), max(2, (y == 0).sum())))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return cross_val_predict(build_rf(seed), X, y, cv=cv, method="predict_proba")[:, 1]
