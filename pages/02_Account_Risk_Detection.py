import streamlit as st

import config
from visualization import data_access, theme as ui
from visualization.investigation_panel import render_account_panel

ui.header("Account Risk Detection", "Ranked accounts with model scores - select one to open its investigation profile")
ctx = data_access.context()
risk = ctx["risk"]

c1, c2, c3, c4 = st.columns([2, 2, 1.5, 2])
q = c1.text_input("Search (ID or username)")
levels = c2.multiselect("Risk level", config.LEVEL_ORDER, default=config.LEVEL_ORDER)
comm_opts = ["All"] + sorted(risk.community_id.unique().tolist())
comm = c3.selectbox("Community", comm_opts)
types = c4.multiselect("Synthetic type (evaluation only)", config.ACCOUNT_TYPES, default=config.ACCOUNT_TYPES)

v = risk[risk.risk_level.isin(levels) & risk.eval_account_type.isin(types)]
if comm != "All":
    v = v[v.community_id == comm]
if q:
    v = v[v.index.str.contains(q, case=False) | v.username.str.contains(q, case=False)]
v = v.sort_values("risk_score", ascending=False)
st.caption(f"{len(v):,} accounts match. Click a row to investigate it.")

view = v.reset_index().rename(columns={"user_id": "Account ID", "username": "Username", "follower_count": "Followers", "following_count": "Following",
                                       "account_age_days": "Account age (d)", "interaction_count": "Interactions", "community_id": "Community",
                                       "anomaly_score": "Anomaly score", "suspicious_probability": "Suspicious prob.", "risk_score": "Risk score",
                                       "risk_level": "Risk level"})
cols = ["Account ID", "Username", "Followers", "Following", "Account age (d)", "Interactions", "Community", "Anomaly score", "Suspicious prob.", "Risk score", "Risk level"]
cfg = {"Risk score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.0f"),
       "Anomaly score": st.column_config.NumberColumn(format="%.2f"), "Suspicious prob.": st.column_config.NumberColumn(format="%.2f")}
sel_uid = None
if len(view):
    try:
        event = st.dataframe(view[cols], hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                             column_config=cfg, key="risk_table", height=360)
        rows = event.selection.rows
        if rows:
            sel_uid = view.iloc[rows[0]]["Account ID"]
    except TypeError:
        ui.table(view[cols], hide_index=True)
    options = view["Account ID"].tolist()[:500]
    pick = st.selectbox("...or choose an account", options, format_func=lambda x: f"{x} - {risk.username[x]} - risk {risk.risk_score[x]:.0f}")
    uid = sel_uid or pick
    st.divider()
    render_account_panel(ctx, uid)
else:
    st.info("No accounts match the filters.")
