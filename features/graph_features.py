"""Graph-derived features (structure of the follow / interaction / social graphs).

Each feature is documented in docs/data_dictionary.md. Efficiency notes:
  * betweenness / closeness use pivot sampling on large graphs (graph/graph_metrics.py)
  * clustering and local density share one triangle count
  * neighbourhood overlap samples at most `overlap_neighbour_sample` neighbours per node
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

import config
from graph import graph_metrics as gm


def compute_graph_features(users: pd.DataFrame, graphs: dict, communities: pd.DataFrame, seed: int = 42,
                           cfg: dict | None = None) -> pd.DataFrame:
    cfg = {**config.GRAPH, **(cfg or {})}
    ids = list(users.user_id)
    n = len(ids)
    F, I, S = graphs["follow"], graphs["interaction"], graphs["social"]
    out = pd.DataFrame(index=pd.Index(ids, name="user_id"))
    take = lambda d: pd.Series(d).reindex(ids).fillna(0.0).to_numpy()

    out["in_degree"] = take(dict(F.in_degree()))
    out["out_degree"] = take(dict(F.out_degree()))
    out["total_degree"] = out.in_degree + out.out_degree
    out["degree_centrality"] = out.total_degree / max(n - 1, 1)
    out["betweenness_centrality"] = take(gm.betweenness(S, cfg["betweenness_pivots"], seed, cfg["exact_below"]))
    out["closeness_centrality"] = take(gm.closeness(S, cfg["closeness_pivots"], seed, cfg["exact_below"]))
    out["pagerank"] = take(nx.pagerank(F, alpha=0.85)) if F.number_of_edges() else 0.0
    clu, dens = gm.triangles_density_clustering(S)
    out["clustering_coefficient"] = take(clu)
    out["neighbour_count"] = take(dict(S.degree()))
    out["avg_neighbour_degree"] = take(nx.average_neighbor_degree(S)) if S.number_of_edges() else 0.0
    out["local_density"] = take(dens)
    out["reciprocity_ratio"] = take(gm.reciprocity_ratio(F))
    out["interaction_in_degree"] = take(dict(I.in_degree()))
    out["interaction_in_weight"] = take(dict(I.in_degree(weight="weight")))

    # shared target ratio: share of my interaction targets that >= k distinct accounts engage with
    k_min = cfg["shared_target_min_sources"]
    in_deg_i = dict(I.in_degree())
    st = {}
    for u in ids:
        tg = list(I.successors(u))
        st[u] = float(np.mean([in_deg_i[t] >= k_min for t in tg])) if tg else 0.0
    out["shared_target_ratio"] = take(st)

    # neighbourhood overlap: mean Jaccard between my neighbour set and a sample of my neighbours' neighbour sets
    rng = np.random.default_rng(seed)
    adj = {u: set(S[u]) for u in ids}
    ov = {}
    for u in ids:
        nu = adj[u]
        if not nu:
            ov[u] = 0.0
            continue
        nb = list(nu)
        if len(nb) > cfg["overlap_neighbour_sample"]:
            nb = [nb[j] for j in rng.choice(len(nb), cfg["overlap_neighbour_sample"], replace=False)]
        ov[u] = float(np.mean([len(nu & adj[v]) / len(nu | adj[v]) for v in nb]))
    out["neighbourhood_overlap"] = take(ov)

    cm = communities.set_index("user_id")
    out["community_id"] = cm.community_id.reindex(ids).fillna(-1).astype(int).to_numpy()
    out["community_size"] = cm.community_size.reindex(ids).fillna(1).to_numpy()
    return out
