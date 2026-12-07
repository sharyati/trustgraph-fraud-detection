"""Detection method 1 & 3: shared interaction targets / repeated engagement with the same posts.

We build a sparse *incidence matrix* X (accounts x items) where X[u, i] = 1 if account u interacted with item i
(an item is a target account for method 1, a post for method 3). Then
    |A and B| = (X X^T)[A, B]      and      Jaccard(A, B) = |A and B| / (|A| + |B| - |A and B|)
Sparse matrix products avoid the naive O(n^2) pair loop, and we process rows in chunks to bound memory.

Items engaged by very many accounts (> max_item_sources) are dropped: everybody interacts with celebrities,
so overlap on them is not evidence of coordination. Jaccard is computed on the remaining "informative" items.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_incidence(df: pd.DataFrame, user_col: str, item_col: str, user_index: pd.Index, max_item_sources: int):
    u = user_index.get_indexer(df[user_col])
    item = pd.factorize(df[item_col])[0]
    pairs = pd.DataFrame({"u": u, "i": item})
    pairs = pairs[pairs.u >= 0].drop_duplicates()
    deg = pairs.groupby("i").u.transform("size")
    pairs = pairs[deg <= max_item_sources]
    n_items = int(item.max()) + 1 if len(item) else 1
    X = sp.csr_matrix((np.ones(len(pairs), dtype=np.float32), (pairs.u.to_numpy(), pairs.i.to_numpy())),
                      shape=(len(user_index), n_items))
    return X


def pairwise_overlap(X: sp.csr_matrix, min_shared: int = 2, chunk: int = 1000) -> pd.DataFrame:
    """All account pairs (a < b) sharing >= min_shared items -> columns a, b, shared, jaccard."""
    n = X.shape[0]
    sizes = np.asarray(X.sum(1)).ravel()
    Xt = X.T.tocsr()
    parts = []
    for s in range(0, n, chunk):
        P = (X[s:s + chunk] @ Xt).tocoo()
        r, c, d = P.row + s, P.col, P.data
        m = (c > r) & (d >= min_shared)
        r, c, d = r[m], c[m], d[m]
        parts.append(pd.DataFrame({"a": r, "b": c, "shared": d, "jaccard": d / (sizes[r] + sizes[c] - d)}))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["a", "b", "shared", "jaccard"])
    return out.astype({"a": int, "b": int})


def rowwise_overlap(X: sp.csr_matrix, a: np.ndarray, b: np.ndarray, chunk: int = 50000):
    """Exact (intersection, jaccard) for specific pairs (a[k], b[k])."""
    sizes = np.asarray(X.sum(1)).ravel()
    inter = np.zeros(len(a))
    for s in range(0, len(a), chunk):
        sl = slice(s, s + chunk)
        inter[sl] = np.asarray(X[a[sl]].multiply(X[b[sl]]).sum(1)).ravel()
    union = sizes[a] + sizes[b] - inter
    return inter, np.divide(inter, union, out=np.zeros(len(a)), where=union > 0)
