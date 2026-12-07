"""MODEL 1 - Isolation Forest (unsupervised anomaly detection, NO labels used).

Isolation Forest isolates points with random splits; unusual points need fewer splits. We rank accounts by anomaly score
(0 = most ordinary, 1 = most unusual after min-max scaling). `contamination` only decides how many accounts are *flagged*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features.feature_pipeline import assert_no_leakage


def fit_isolation_forest(features: pd.DataFrame, columns=None, contamination: float | None = None,
                         n_estimators: int | None = None, seed: int = 42):
    cols = list(columns or config.ISOLATION_FEATURES)
    assert_no_leakage(cols)
    contamination = config.ISOLATION["contamination"] if contamination is None else contamination
    n_estimators = n_estimators or config.ISOLATION["n_estimators"]
    X = features[cols].replace([np.inf, -np.inf], np.nan)
    # log1p tames heavy-tailed counts so one huge hub does not dominate the scaling
    X = np.log1p(X.clip(lower=0))
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("iforest", IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed, n_jobs=-1))])
    pipe.fit(X)
    raw = -pipe.score_samples(X)
    rng = raw.max() - raw.min()
    score = (raw - raw.min()) / rng if rng > 0 else np.zeros(len(raw))
    thr = np.quantile(score, 1 - contamination)
    out = pd.DataFrame({"anomaly_score": score, "anomaly_flag": (score >= thr) & (score > 0)}, index=features.index)
    return pipe, out
