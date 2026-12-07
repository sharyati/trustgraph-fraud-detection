import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from graph.subgraph_explorer import build_subgraph, ego_nodes
from visualization import data_access, network_visualization as nv, theme as ui
from visualization.investigation_panel import community_report_markdown

ui.header("Community Intelligence", "Louvain communities, their density, shared-target behaviour and coordination")
ctx = data_access.context()
comm, risk, feats = ctx["communities"], ctx["risk"], ctx["features"]
ui.note("A dense community is not automatically fraudulent: genuine friend groups are dense too. "
        "'Review priority' only rises when several independent indicators agree. Ground-truth columns are for retrospective evaluation.")
coord_mean = ctx["coord_accounts"].set_index("user_id").coordination_score.groupby(risk.community_id).mean().rename("mean_coordination_score")
view = comm.set_index("community_id").join(coord_mean).reset_index()
cols = ["community_id", "size", "flagged_accounts", "flagged_pct", "internal_density", "internal_interaction_ratio", "avg_shared_target_ratio",
        "mean_coordination_score", "avg_risk_score", "review_priority", "suspicious_community", "gt_suspicious_pct"]
ui.table(view[cols], hide_index=True, height=300,
         column_config={"flagged_pct": st.column_config.NumberColumn("flagged %", format="percent"),
                        "gt_suspicious_pct": st.column_config.NumberColumn("synthetic suspicious % (eval)", format="percent"),
                        "internal_interaction_ratio": st.column_config.NumberColumn("internal interaction share", format="percent")})

st.subheader("Communities in colour")
top_c = comm.sort_values("size", ascending=False).head(8).community_id.tolist()
sel_nodes = set()
for c in top_c:
    mem = risk[risk.community_id == c].index
    deg = feats.loc[mem].total_degree.sort_values(ascending=False)
    sel_nodes |= set(deg.index[:60])
H = build_subgraph(ctx["social_g"], None, sel_nodes, {"follow", "interaction"})
H.remove_edges_from([(u, v) for u, v in H.edges() if risk.community_id[u] != risk.community_id[v]])   # keep each community's own structure readable


@st.cache_data(show_spinner="Laying out communities...")
def comm_layout(nodes: tuple, _H):
    return {k: v.tolist() for k, v in nv.layout(_H, seed=3).items()}


pos = {k: np.array(v) for k, v in comm_layout(tuple(sorted(sel_nodes)), H).items()}
fig = go.Figure()
xs, ys = [], []
for u, v in H.edges():
    xs += [pos[u][0], pos[v][0], None]; ys += [pos[u][1], pos[v][1], None]
fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#2a3b63", width=0.6), hoverinfo="skip", showlegend=False))
palette = px.colors.qualitative.Bold + px.colors.qualitative.Safe
for i, c in enumerate(top_c):
    nodes = [n for n in H.nodes if risk.community_id[n] == c]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers", name=f"community {c}",
                             marker=dict(size=9, color=palette[i % len(palette)]),
                             hovertext=[f"{risk.username[n]} - risk {risk.risk_score[n]:.0f}" for n in nodes], hoverinfo="text"))
fig.update_layout(height=520, xaxis=dict(visible=False), yaxis=dict(visible=False), title="8 largest communities (up to 60 best-connected members each)")
ui.plot(fig, key="comm_graph")

st.subheader("Inspect a community")
order = comm.sort_values("review_priority", ascending=False).community_id.tolist()
cid = st.selectbox("Community (sorted by review priority)", order, format_func=lambda c: f"Community {c} - {int(comm.set_index('community_id').loc[c, 'size'])} accounts")
row = comm.set_index("community_id").loc[cid]
st.markdown(f"**Why investigate:** {row.why_investigate}")
mem = risk[risk.community_id == cid].sort_values("risk_score", ascending=False)
ui.table(mem[["username", "risk_score", "risk_level", "suspicious_probability", "coordination_score", "coordination_group_id", "recommended_action"]].reset_index(),
         hide_index=True, height=320)
if len(mem) > 1:
    nodes = set(mem.index[:120])
    H2 = build_subgraph(ctx["social_g"], ctx["coord_g"], nodes, {"follow", "interaction", "coordination"})
    ui.plot(nv.network_figure(H2, nv.layout(H2), risk, None, f"Community {cid}: top {len(nodes)} members by risk", 480), key=f"cm_{cid}")
with st.expander("Community investigation report (Markdown)"):
    st.markdown(community_report_markdown(ctx, int(cid)))
