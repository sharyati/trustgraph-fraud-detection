import networkx as nx
import numpy as np
import streamlit as st

import config
from graph.subgraph_explorer import build_subgraph
from visualization import dashboard_charts as ch, data_access, network_visualization as nv, theme as ui

ui.header("Network Overview", "Platform-wide picture of SocialSphere (synthetic data)")
ctx = data_access.context()
risk, comm, ev = ctx["risk"], ctx["communities"], ctx["eval"]
n = len(risk)
density = ctx["follow_g"].number_of_edges() / max(n * (n - 1), 1)
flagged = int((risk.risk_score >= config.FLAG_THRESHOLD).sum())
g = ev["models"]["Graph-enhanced"]
ui.kpi_row([("Total accounts", f"{n:,}"), ("Total relationships", f"{ctx['follow_g'].number_of_edges():,}", "follow edges"),
            ("Total interactions", f"{len(ctx['interactions']):,}"),
            ("Suspicious accounts flagged", f"{flagged:,}", f"risk >= {config.FLAG_THRESHOLD}", "warn")])
ui.kpi_row([("Suspicious communities", f"{int(comm.suspicious_community.sum())}", f"of {len(comm)} detected", "warn"),
            ("Average risk score", f"{risk.risk_score.mean():.1f}"), ("Network density", f"{density:.4f}", "follow graph"),
            ("Detection model PR-AUC", f"{g['pr_auc']:.3f}", "graph-enhanced RF, held-out synthetic test", "ok")])
ui.note("Model performance is measured on synthetic data with planted patterns - it says nothing about real-world accuracy.")


@st.cache_data(show_spinner="Laying out network...")
def sample_layout(nodes: tuple, _H) -> dict:
    return {k: v.tolist() for k, v in nv.layout(_H).items()}


st.subheader("Network sample")
c1, c2 = st.columns([3, 1])
n_rand = c2.slider("Random accounts in sample", 100, 600, 300, 50)
c2.caption("The sample always includes the 120 highest-risk accounts, so the whole graph is never drawn at once.")
rng = np.random.default_rng(1)
top = list(risk.sort_values("risk_score", ascending=False).index[:120])
rest = [x for x in risk.index if x not in set(top)]
nodes = set(top) | set(rng.choice(rest, min(n_rand, len(rest)), replace=False))
H = build_subgraph(ctx["social_g"], ctx["coord_g"], nodes, {"follow", "interaction", "coordination"})
pos = {k: np.array(v) for k, v in sample_layout(tuple(sorted(nodes)), H).items()}
with c1:
    ui.plot(nv.network_figure(H, pos, risk, None, f"{len(nodes)} accounts, {H.number_of_edges()} links (node colour = risk level)", 560), key="overview_net")

a, b = st.columns(2)
with a:
    ui.plot(ch.risk_histogram(risk), key="ov_risk")
with b:
    ui.plot(ch.account_type_bar(risk), key="ov_types")
a, b = st.columns(2)
with a:
    ui.plot(ch.community_size_bar(comm), key="ov_comm")
with b:
    ui.plot(ch.interaction_types(ctx["interactions"]), key="ov_itypes")
ui.plot(ch.interactions_over_time(ctx["interactions"]), key="ov_time")
