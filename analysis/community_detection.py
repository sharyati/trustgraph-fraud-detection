"""Louvain community detection on the undirected social graph (NetworkX's built-in implementation).

Ground-truth labels are NEVER used here - communities come from edge structure only.
"""
from __future__ import annotations

import networkx as nx
import pandas as pd

import config


def detect_communities(G: nx.Graph, seed: int = 42, resolution: float | None = None) -> pd.DataFrame:
    """Return user_id, community_id (0 = largest), community_size. Isolated nodes become singleton communities."""
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=["user_id", "community_id", "community_size"])
    res = config.GRAPH["louvain_resolution"] if resolution is None else resolution
    parts = nx.community.louvain_communities(G, weight="weight", resolution=res, seed=seed)
    parts = sorted(parts, key=lambda s: (-len(s), min(s)))                 # deterministic ids, biggest first
    rows = [(u, cid, len(p)) for cid, p in enumerate(parts) for u in p]
    return pd.DataFrame(rows, columns=["user_id", "community_id", "community_size"]).sort_values("user_id").reset_index(drop=True)
