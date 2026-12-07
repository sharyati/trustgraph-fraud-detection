"""Plotly network drawing. Nodes carry customdata=user_id so Streamlit can read click selections."""
from __future__ import annotations

import networkx as nx
import numpy as np
import plotly.graph_objects as go

import config
from visualization.theme import CYAN, ORANGE, RISK_COLORS

EDGE_STYLE = {"coordination": dict(color=ORANGE, width=2.4), "interaction": dict(color="#38bdf8", width=1.2),
              "follow": dict(color="#52648a", width=0.8)}


def layout(G: nx.Graph, seed: int = 7) -> dict:
    n = G.number_of_nodes()
    if n == 0:
        return {}
    if n == 1:
        return {next(iter(G.nodes)): np.array([0.0, 0.0])}
    return nx.spring_layout(G, seed=seed, k=1.2 / np.sqrt(n), iterations=80)


def network_figure(H: nx.Graph, pos: dict, info, center: str | None = None, title: str = "", height: int = 640) -> go.Figure:
    """H: graph whose edges may carry 'kinds'. info: DataFrame indexed by user_id (username, risk_score, risk_level, community_id)."""
    fig = go.Figure()
    buckets = {"coordination": [], "interaction": [], "follow": []}
    for u, v, d in H.edges(data=True):
        ks = d.get("kinds") or ["follow"]
        k = "coordination" if "coordination" in ks else "interaction" if "interaction" in ks else "follow"
        buckets[k].append((u, v, ks))
    for kind, edges in buckets.items():
        if not edges:
            continue
        xs, ys = [], []
        for u, v, _ in edges:
            xs += [pos[u][0], pos[v][0], None]; ys += [pos[u][1], pos[v][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=EDGE_STYLE[kind], hoverinfo="skip", name=f"{kind} edge", opacity=0.75))
    mid = [((pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2, f"{info.username.get(u, u)} - {info.username.get(v, v)}<br>{', '.join(k)}")
           for e in buckets.values() for u, v, k in e]
    if mid and len(mid) <= 1500:
        fig.add_trace(go.Scatter(x=[m[0] for m in mid], y=[m[1] for m in mid], mode="markers", marker=dict(size=7, opacity=0),
                                 hovertext=[m[2] for m in mid], hoverinfo="text", showlegend=False))
    deg = dict(H.degree())
    nbrs = set(H.neighbors(center)) if center in H else set()
    for level in config.LEVEL_ORDER:
        nodes = [n for n in H.nodes if n in info.index and info.risk_level[n] == level and n != center]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers", name=f"{level} risk",
            customdata=nodes,
            marker=dict(color=RISK_COLORS[level], size=[8 + 2.2 * np.sqrt(deg[n]) for n in nodes],
                        line=dict(color=[CYAN if n in nbrs else "#0b1220" for n in nodes], width=[2 if n in nbrs else 0.5 for n in nodes])),
            hovertext=[f"<b>{info.username[n]}</b> ({n})<br>risk {info.risk_score[n]:.0f} - {level}<br>community {info.community_id[n]}"
                       f"<br>followers {info.follower_count[n]:,}" for n in nodes], hoverinfo="text"))
    if center in H and center in info.index:
        fig.add_trace(go.Scatter(x=[pos[center][0]], y=[pos[center][1]], mode="markers+text", name="selected", customdata=[center],
                                 text=[info.username[center]], textposition="top center",
                                 marker=dict(size=26, color=RISK_COLORS[info.risk_level[center]], symbol="star", line=dict(color="white", width=2)),
                                 hovertext=f"<b>{info.username[center]}</b> (selected)<br>risk {info.risk_score[center]:.0f}", hoverinfo="text"))
    fig.update_layout(title=title, height=height, showlegend=True, xaxis=dict(visible=False), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=-0.02), hovermode="closest", margin=dict(l=5, r=5, t=45, b=5))
    return fig
