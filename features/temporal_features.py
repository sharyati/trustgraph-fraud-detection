"""Temporal features: *when* and *how regularly* an account interacts.

Zero/one-interaction accounts get neutral defaults (documented in docs/data_dictionary.md):
  interval features -> full window length, cv -> 1.0 (the value of a random Poisson process), others -> 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

WINDOW_MIN = config.WINDOW_DAYS * 1440.0
SHORT_GAP_MIN = 360.0        # gaps < 6h are "within-session" gaps; longer gaps are sleep/offline time


def hour_histogram(user_ids, interactions: pd.DataFrame) -> np.ndarray:
    """(n_users x 24) matrix: number of interactions per hour of day."""
    idx = pd.Index(user_ids)
    H = np.zeros((len(idx), 24))
    if len(interactions) == 0:
        return H
    pos = idx.get_indexer(interactions.source_user_id)
    hr = interactions.interaction_timestamp.dt.hour.to_numpy()
    ok = pos >= 0
    np.add.at(H, (pos[ok], hr[ok]), 1)
    return H


def compute_temporal_features(users: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    ids = users.user_id.to_numpy()
    n = len(ids)
    res = pd.DataFrame({
        "avg_interval_min": WINDOW_MIN, "std_interval_min": 0.0, "median_interval_min": WINDOW_MIN,
        "interval_cv_short": 1.0, "short_gap_ratio": 0.0, "max_events_10min": 0.0, "unusual_hours_pct": 0.0,
    }, index=pd.Index(ids, name="user_id"))
    if len(interactions) < 2:
        return res
    pos = pd.Index(ids).get_indexer(interactions.source_user_id)
    ts = interactions.interaction_timestamp
    tmin = ((ts - ts.min()) / pd.Timedelta(minutes=1)).to_numpy()
    hr = ts.dt.hour.to_numpy()
    ok = pos >= 0
    pos, tmin, hr = pos[ok], tmin[ok], hr[ok]
    order = np.lexsort((tmin, pos))
    pos, tmin, hr = pos[order], tmin[order], hr[order]

    # inter-event gaps (only between consecutive events of the SAME account)
    same = pos[1:] == pos[:-1]
    g = pd.DataFrame({"pos": pos[1:][same], "gap": (tmin[1:] - tmin[:-1])[same]})
    if len(g):
        a = g.groupby("pos").gap.agg(["mean", "std", "median"])
        res.iloc[a.index, res.columns.get_loc("avg_interval_min")] = a["mean"].to_numpy()
        res.iloc[a.index, res.columns.get_loc("std_interval_min")] = a["std"].fillna(0).to_numpy()
        res.iloc[a.index, res.columns.get_loc("median_interval_min")] = a["median"].to_numpy()
        # robust coefficient of variation of within-session gaps: 1.4826 * MAD / median (about 1.0 for a random/Poisson
        # process, near 0 for a timer). MAD makes it resistant to the odd long gap or campaign burst.
        sg = g[g.gap < SHORT_GAP_MIN].copy()
        med = sg.groupby("pos").gap.median()
        sg["dev"] = (sg.gap - sg.pos.map(med)).abs()
        mad = sg.groupby("pos").dev.median()
        cnt = sg.groupby("pos").gap.size()
        rcv = (1.4826 * mad / med.replace(0, np.nan)).where(cnt >= 3).dropna()
        res.iloc[rcv.index, res.columns.get_loc("interval_cv_short")] = rcv.to_numpy()
        ratio = (g.gap <= 5).groupby(g.pos).mean()
        res.iloc[ratio.index, res.columns.get_loc("short_gap_ratio")] = ratio.to_numpy()

    # maximum number of events in any 10-minute window
    uniq, start = np.unique(pos, return_index=True)
    ends = np.append(start[1:], len(pos))
    mx = np.zeros(n)
    for u_, s_, e_ in zip(uniq, start, ends):
        seg = tmin[s_:e_]
        mx[u_] = (np.searchsorted(seg, seg + 10.0, side="right") - np.arange(len(seg))).max()
    res["max_events_10min"] = mx

    night = pd.Series((hr < 5).astype(float)).groupby(pos).mean()
    res.iloc[night.index, res.columns.get_loc("unusual_hours_pct")] = night.to_numpy()
    return res


def neighbour_timing_similarity(n: int, H: np.ndarray, edge_u: np.ndarray, edge_v: np.ndarray) -> np.ndarray:
    """Mean cosine similarity between an account's 24-hour activity profile and its neighbours' profiles."""
    norm = np.linalg.norm(H, axis=1, keepdims=True)
    Hn = np.divide(H, norm, out=np.zeros_like(H), where=norm > 0)
    if len(edge_u) == 0:
        return np.zeros(n)
    u = np.concatenate([edge_u, edge_v]); v = np.concatenate([edge_v, edge_u])
    sim = (Hn[u] * Hn[v]).sum(1)
    total = np.bincount(u, weights=sim, minlength=n)
    cnt = np.bincount(u, minlength=n)
    return np.divide(total, cnt, out=np.zeros(n), where=cnt > 0)
