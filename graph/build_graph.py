"""Construct the four TrustGraph graph representations.

GRAPH 1  follow graph        nx.DiGraph  - who follows whom. Used for degree, PageRank, reciprocity.
GRAPH 2  interaction graph   nx.DiGraph  - weighted: weight = number of interactions source -> target.
GRAPH 3  social graph        nx.Graph    - undirected union of 1 and 2, edge weight = follow_flag + log1p(interactions).
                                           Used for community detection, centrality and neighbourhood features.
GRAPH 4  coordination graph  nx.Graph    - an edge only where the coordination engine found multi-signal evidence.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def build_follow_graph(users: pd.DataFrame, follows: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(users.user_id)                                      # isolated accounts stay in the graph
    G.add_edges_from(zip(follows.source_user_id, follows.target_user_id))
    return G


def build_interaction_graph(users: pd.DataFrame, interactions: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(users.user_id)
    if len(interactions):
        agg = interactions.groupby(["source_user_id", "target_user_id"]).size().reset_index(name="weight")
        G.add_weighted_edges_from(agg.itertuples(index=False, name=None))   # repeated interactions -> larger weight
    return G


def build_social_graph(users: pd.DataFrame, follows: pd.DataFrame, interactions: pd.DataFrame) -> nx.Graph:
    def undirected(df, a, b):
        x, y = df[a].to_numpy().astype(str), df[b].to_numpy().astype(str)
        lt = x < y
        return pd.DataFrame({"a": np.where(lt, x, y), "b": np.where(lt, y, x)})
    fo = undirected(follows, "source_user_id", "target_user_id").drop_duplicates().assign(follow=1)
    it = undirected(interactions, "source_user_id", "target_user_id")
    it = it.groupby(["a", "b"]).size().reset_index(name="interactions") if len(it) else pd.DataFrame(columns=["a", "b", "interactions"])
    e = fo.merge(it, on=["a", "b"], how="outer").fillna({"follow": 0, "interactions": 0})
    e = e[e.a != e.b]
    e["weight"] = e.follow + np.log1p(e.interactions)
    G = nx.Graph()
    G.add_nodes_from(users.user_id)
    G.add_edges_from((r.a, r.b, dict(follow=int(r.follow), interactions=int(r.interactions), weight=float(r.weight)))
                     for r in e.itertuples(index=False))
    return G


def build_coordination_graph(users: pd.DataFrame, pairs: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(users.user_id)
    if pairs is not None and len(pairs):
        G.add_weighted_edges_from(zip(pairs.user_a, pairs.user_b, pairs.pair_score))
    return G


def build_all_graphs(raw: dict, coordination_pairs: pd.DataFrame | None = None) -> dict[str, nx.Graph]:
    users, follows, inter = raw["users"], raw["follows"], raw["interactions"]
    return {
        "follow": build_follow_graph(users, follows),
        "interaction": build_interaction_graph(users, inter),
        "social": build_social_graph(users, follows, inter),
        "coordination": build_coordination_graph(users, coordination_pairs),
    }
