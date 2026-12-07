import pandas as pd

from analysis.community_detection import detect_communities
from graph.build_graph import build_all_graphs, build_coordination_graph
from graph.subgraph_explorer import build_subgraph, ego_nodes


def test_node_and_edge_counts(raw, pipeline):
    G = pipeline["graphs"]
    n = len(raw["users"])
    assert all(G[k].number_of_nodes() == n for k in G)
    assert G["follow"].number_of_edges() == len(raw["follows"])
    assert G["follow"].is_directed() and not G["social"].is_directed()
    assert sum(d["weight"] for *_, d in G["interaction"].edges(data=True)) == len(raw["interactions"])   # repeats raise weight


def test_social_graph_edges_carry_types(pipeline):
    for _, _, d in list(pipeline["graphs"]["social"].edges(data=True))[:200]:
        assert d["follow"] in (0, 1) and d["interactions"] >= 0 and d["weight"] > 0


def test_empty_inputs_are_handled(raw):
    empty = {k: v.iloc[0:0] for k, v in raw.items()}
    empty["users"] = raw["users"].iloc[:5]
    G = build_all_graphs(empty)
    assert G["social"].number_of_nodes() == 5 and G["social"].number_of_edges() == 0
    assert build_coordination_graph(empty["users"], pd.DataFrame()).number_of_edges() == 0


def test_communities_cover_all_nodes_and_handle_singletons(raw, pipeline):
    com = detect_communities(pipeline["graphs"]["social"], seed=1)
    assert set(com.user_id) == set(raw["users"].user_id)
    assert com.groupby("community_id").size().eq(com.groupby("community_id").community_size.first()).all()
    G = build_all_graphs({**{k: v.iloc[0:0] for k, v in raw.items()}, "users": raw["users"].iloc[:4]})
    assert detect_communities(G["social"]).community_size.eq(1).all()             # every node its own community
    assert len(detect_communities(build_all_graphs({**{k: v.iloc[0:0] for k, v in raw.items()}, "users": raw["users"].iloc[:0]})["social"])) == 0


def test_ego_subgraph(pipeline):
    S, C = pipeline["graphs"]["social"], pipeline["graphs"]["coordination"]
    hub = max(S.degree, key=lambda x: x[1])[0]
    nodes = ego_nodes(S, hub, depth=1, max_nodes=15)
    assert hub in nodes and len(nodes) <= 15
    H = build_subgraph(S, C, nodes, {"follow"})
    assert all(d["kinds"] == ["follow"] for *_, d in H.edges(data=True))
    assert ego_nodes(S, "does_not_exist") == set()
