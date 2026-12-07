"""Detection method 2: temporal synchronisation.

Two accounts are *synchronised on a post* when they both interacted with it within W minutes of each other.
We count, for every account pair, on how many DISTINCT posts that happened (for W = 1, 5, 15 minutes).

Efficiency: events are sorted by (post, time). A single `searchsorted` finds, for every event, the last event on the
same post that is <= W minutes later; pairs are then expanded with vectorised NumPy (no Python loops over events),
processed in chunks to cap memory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synchronized_pairs(u: np.ndarray, post: np.ndarray, t: np.ndarray, n_users: int,
                       windows=(1, 5, 15), chunk: int = 200_000) -> pd.DataFrame:
    """u: account index per event, post: post code per event, t: minutes since window start (< 1e6)."""
    cols = [f"synced_w{w}" for w in windows]
    if len(u) < 2:
        return pd.DataFrame(columns=["a", "b"] + cols)
    order = np.lexsort((t, post))
    u, post, t = u[order], post[order], t[order].astype(float)
    key = post.astype(np.float64) * 1e6 + t                          # lexicographic (post, time) as one sortable number
    N = len(u)
    right = np.searchsorted(key, key + max(windows), side="right")
    cnt = np.maximum(right - (np.arange(N) + 1), 0)
    n_posts = int(post.max()) + 1
    found = {w: [] for w in windows}
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        c = cnt[s:e]
        if c.sum() == 0:
            continue
        ii = np.repeat(np.arange(s, e), c)
        offs = np.arange(len(ii)) - np.repeat(np.cumsum(c) - c, c)
        jj = ii + 1 + offs
        diff_user = u[ii] != u[jj]
        ii, jj = ii[diff_user], jj[diff_user]
        a, b = np.minimum(u[ii], u[jj]), np.maximum(u[ii], u[jj])
        d = t[jj] - t[ii]
        pair_post = (a.astype(np.int64) * n_users + b) * n_posts + post[ii]
        for w in windows:
            found[w].append(np.unique(pair_post[d <= w]))               # distinct (pair, post) combos in this chunk
    series = []
    for w in windows:
        allk = np.unique(np.concatenate(found[w])) if found[w] else np.array([], dtype=np.int64)
        pairs, counts = np.unique(allk // n_posts, return_counts=True)  # distinct posts per pair
        series.append(pd.Series(counts, index=pairs, name=f"synced_w{w}"))
    df = pd.concat(series, axis=1).fillna(0).astype(int)
    df["a"], df["b"] = (df.index.to_numpy() // n_users), (df.index.to_numpy() % n_users)
    return df.reset_index(drop=True)[["a", "b"] + cols]
