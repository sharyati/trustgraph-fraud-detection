import numpy as np
import pandas as pd
import streamlit as st

import config
from graph.subgraph_explorer import build_subgraph, ego_nodes
from visualization import data_access, network_visualization as nv, theme as ui
from visualization.investigation_panel import render_account_panel

ui.header("Network Explorer", "Investigate one account and its neighbourhood. Never the whole graph at once.")
ctx = data_access.context()
risk, social, coord = ctx["risk"], ctx["social_g"], ctx["coord_g"]

# a click on a node (handled below) stores a pending selection; apply it BEFORE the selectbox widget is created
if "pending_user" in st.session_state:
    st.session_state["explorer_user"] = st.session_state.pop("pending_user")
if "explorer_user" not in st.session_state:
    st.session_state["explorer_user"] = risk.risk_score.idxmax()

with st.sidebar:
    st.markdown("### Explorer controls")
    q = st.text_input("Search account (ID or username)")
    pool = risk
    if q:
        pool = risk[risk.index.str.contains(q, case=False) | risk.username.str.contains(q, case=False)]
    options = pool.sort_values("risk_score", ascending=False).index.tolist()[:300]
    if st.session_state["explorer_user"] not in options:
        options = [st.session_state["explorer_user"]] + options
    uid = st.selectbox("Account", options, key="explorer_user", format_func=lambda x: f"{x} - {risk.username[x]} - risk {risk.risk_score[x]:.0f}")
    depth = st.radio("Neighbourhood depth", [1, 2], horizontal=True, help="1 = direct connections, 2 = friends of friends")
    max_nodes = st.slider("Max nodes drawn", 20, 400, 120, 10)
    kinds = st.multiselect("Edge types", ["follow", "interaction", "coordination"], default=["follow", "interaction", "coordination"])
    min_level = st.selectbox("Show neighbours with risk at least", config.LEVEL_ORDER, index=0)

prio = risk.risk_score.to_dict()
nodes = ego_nodes(social, uid, depth, max_nodes, prio)
comm_opts = sorted({int(risk.community_id[n]) for n in nodes})
with st.sidebar:
    comm_pick = st.selectbox("Community filter", ["All"] + comm_opts)
min_rank = config.LEVEL_ORDER.index(min_level)
nodes = {n for n in nodes if n == uid or (config.LEVEL_ORDER.index(risk.risk_level[n]) >= min_rank
                                           and (comm_pick == "All" or risk.community_id[n] == comm_pick))}
H = build_subgraph(social, coord, nodes, set(kinds))
pos = nv.layout(H, seed=11)
n_edges = H.number_of_edges()
st.caption(f"Showing {H.number_of_nodes()} accounts and {n_edges} links around **{risk.username[uid]}** "
           f"(cyan ring = direct neighbour; orange = coordination edge; blue = interaction; grey = follow).")
fig = nv.network_figure(H, pos, risk, uid, "", 640)
try:
    event = st.plotly_chart(fig, key=f"explorer_chart_{uid}", on_select="rerun", selection_mode="points", width="stretch")
    pts = event.selection.points if event and event.selection else []
    if pts:
        cd = pts[0].get("customdata")
        new = cd[0] if isinstance(cd, (list, tuple)) else cd
        if isinstance(new, str) and new in risk.index and new != uid:
            st.session_state["pending_user"] = new
            st.rerun()
    st.caption("Click a node to re-centre the explorer on it. The account selector in the sidebar always works too.")
except TypeError:
    ui.plot(fig, key=f"explorer_chart_{uid}")
    st.caption("This Streamlit version cannot report plot clicks; use the account selector in the sidebar.")

if n_edges:
    rows = [dict(a=risk.username[a], b=risk.username[b], types=", ".join(d["kinds"]), a_risk=risk.risk_score[a], b_risk=risk.risk_score[b])
            for a, b, d in H.edges(data=True) if uid in (a, b)]
    with st.expander(f"Direct connections of the selected account ({len(rows)})"):
        ui.table(pd.DataFrame(rows), hide_index=True)
st.divider()
render_account_panel(ctx, uid)
