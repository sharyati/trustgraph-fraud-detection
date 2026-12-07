"""Small helpers shared by the graph code."""
from __future__ import annotations

import numpy as np
import networkx as nx


def safe_div(a, b, default: float = 0.0):
    """a / b with zero (or NaN) denominators replaced by `default` - works on scalars and arrays."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.full(np.broadcast(a, b).shape, default, dtype=float)
    np.divide(a, b, out=out, where=(b != 0) & ~np.isnan(b))
    return out if out.ndim else float(out)


def largest_component(G: nx.Graph) -> set:
    """Node set of the largest (weakly) connected component; empty set for an empty graph."""
    if G.number_of_nodes() == 0:
        return set()
    comps = nx.weakly_connected_components(G) if G.is_directed() else nx.connected_components(G)
    return max(comps, key=len)


def edge_frame(G: nx.Graph):
    """Edge list as a DataFrame (source, target + all edge attributes)."""
    import pandas as pd
    return nx.to_pandas_edgelist(G) if G.number_of_edges() else pd.DataFrame(columns=["source", "target"])
