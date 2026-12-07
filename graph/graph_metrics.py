"""Graph metrics with efficiency guards.

Exact betweenness/closeness are O(n*m) - far too slow for ~9,000 nodes in pure Python.
For big graphs we use *pivot sampling*: run a limited number of single-source shortest-path searches from random
pivot nodes and extrapolate. Small graphs (<= exact_below nodes) are computed exactly.
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np


def betweenness(G: nx.Graph, k: int = 150, seed: int = 42, exact_below: int = 1500) -> dict:
    n = G.number_of_nodes()
    if n == 0:
        return {}
    if n <= exact_below or k >= n:
        return nx.betweenness_centrality(G)
    return nx.betweenness_centrality(G, k=k, seed=seed)          # Brandes with k sampled sources


def closeness(G: nx.Graph, k: int = 200, seed: int = 42, exact_below: int = 1500) -> dict:
    """Closeness handles disconnected graphs: (share of pivots that reach u) * (1 / mean distance to those pivots)."""
    n = G.number_of_nodes()
    if n == 0:
        return {}
    if n <= exact_below or k >= n:
        return nx.closeness_centrality(G)                         # Wasserman-Faust form -> safe on disconnected graphs
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes)
    pivots = [nodes[j] for j in rng.choice(n, size=k, replace=False)]
    dist_sum, reached = defaultdict(float), defaultdict(int)
    for p in pivots:
        for node, d in nx.single_source_shortest_path_length(G, p).items():
            if d > 0:
                dist_sum[node] += d
                reached[node] += 1
    return {u: (reached[u] / k) * (reached[u] / dist_sum[u]) if dist_sum[u] > 0 else 0.0 for u in nodes}


def reciprocity_ratio(D: nx.DiGraph) -> dict:
    """Share of a node's out-neighbours that follow it back (0 when it follows nobody)."""
    out = {}
    for u in D.nodes:
        succ = set(D.successors(u))
        out[u] = len(succ & set(D.predecessors(u))) / len(succ) if succ else 0.0
    return out


def triangles_density_clustering(G: nx.Graph):
    """Return (clustering, local_density) dicts from ONE triangle count.

    clustering  = 2*T / (d*(d-1))                 how many of my neighbours know each other
    local_dens. = (d + T) / (d*(d+1)/2)           density of my ego network (me + neighbours)
    """
    tri = nx.triangles(G)
    clu, dens = {}, {}
    for u, d in G.degree():
        t = tri[u]
        clu[u] = 2 * t / (d * (d - 1)) if d > 1 else 0.0
        dens[u] = (d + t) / (d * (d + 1) / 2) if d > 0 else 0.0
    return clu, dens
