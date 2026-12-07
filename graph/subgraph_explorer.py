"""Neighbourhood extraction for the Network Explorer (never render the whole graph)."""
from __future__ import annotations

import networkx as nx


def ego_nodes(G: nx.Graph, center: str, depth: int = 1, max_nodes: int = 150, priority: dict | None = None) -> set:
    """BFS neighbourhood of `center`. When it is larger than max_nodes keep the highest-`priority` nodes
    (priority = risk score) so the most relevant neighbours are always visible."""
    if center not in G:
        return set()
    seen, frontier = {center}, {center}
    for _ in range(max(1, depth)):
        nxt = set()
        for u in frontier:
            nxt.update(G.neighbors(u))
        nxt -= seen
        room = max_nodes - len(seen)
        if room <= 0:
            break
        if len(nxt) > room:
            key = (lambda n: -(priority.get(n, 0.0))) if priority else (lambda n: -G.degree(n))
            nxt = set(sorted(nxt, key=key)[:room])
        seen |= nxt
        frontier = nxt
    return seen


def edge_kinds(social: nx.Graph, coord: nx.Graph | None, u: str, v: str) -> list[str]:
    kinds = []
    d = social.get_edge_data(u, v) or {}
    if d.get("follow"):
        kinds.append("follow")
    if d.get("interactions"):
        kinds.append("interaction")
    if coord is not None and coord.has_edge(u, v):
        kinds.append("coordination")
    return kinds


def build_subgraph(social: nx.Graph, coord: nx.Graph | None, nodes: set, kinds: set | None = None) -> nx.Graph:
    """Induced subgraph over `nodes` (+ coordination edges). Each edge carries a 'kinds' list; edges whose kinds do not
    intersect the requested `kinds` filter are dropped."""
    H = nx.Graph()
    H.add_nodes_from(nodes)
    for u, v in social.subgraph(nodes).edges():
        H.add_edge(u, v)
    if coord is not None:
        for u, v in coord.subgraph(nodes).edges():
            H.add_edge(u, v)
    for u, v in list(H.edges()):
        ks = edge_kinds(social, coord, u, v)
        if kinds is not None:
            ks = [k for k in ks if k in kinds]
        if not ks:
            H.remove_edge(u, v)
        else:
            H[u][v]["kinds"] = ks
    return H
