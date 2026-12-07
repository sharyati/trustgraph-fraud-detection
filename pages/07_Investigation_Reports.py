import json

import pandas as pd
import streamlit as st

import config
from visualization import data_access, theme as ui
from visualization.investigation_panel import account_report_markdown, community_report_markdown

ui.header("Investigation Reports", "Generate and export reports (CSV and Markdown - no paid services)")
ctx = data_access.context()
risk, comm, p = ctx["risk"], ctx["communities"], data_access.paths()
t1, t2, t3, t4 = st.tabs(["Account report", "Community report", "Exports", "Pipeline reports"])
with t1:
    uid = st.selectbox("Account", risk.sort_values("risk_score", ascending=False).index.tolist()[:500],
                       format_func=lambda x: f"{x} - {risk.username[x]} - risk {risk.risk_score[x]:.0f}")
    md = account_report_markdown(ctx, uid)
    st.download_button("Download account report (.md)", md, file_name=f"account_report_{uid}.md", mime="text/markdown")
    st.markdown(md)
with t2:
    cid = st.selectbox("Community", comm.sort_values("review_priority", ascending=False).community_id.tolist())
    md = community_report_markdown(ctx, int(cid))
    st.download_button("Download community report (.md)", md, file_name=f"community_report_{cid}.md", mime="text/markdown")
    st.markdown(md)
with t3:
    out = risk.reset_index().drop(columns=[c for c in risk.columns if c.startswith("eval_")] if st.checkbox("Exclude synthetic ground-truth columns", True) else [])
    st.download_button("Account risk ranking (.csv)", out.sort_values("risk_score", ascending=False).to_csv(index=False), "account_risk_ranking.csv", "text/csv")
    sus = comm[comm.suspicious_community]
    st.download_button("Suspicious community summary (.csv)", sus.to_csv(index=False), "suspicious_communities.csv", "text/csv")
    st.download_button("Coordination groups (.csv)", ctx["coord_groups"].to_csv(index=False), "coordination_groups.csv", "text/csv")
    st.download_button("Model evaluation (.json)", json.dumps(ctx["eval"], indent=1), "model_evaluation.json", "application/json")
    st.download_button("Model comparison (.csv)", ctx["model_comparison"].to_csv(index=False), "model_comparison.csv", "text/csv")
with t4:
    files = sorted(p.reports.glob("*.md"))
    if not files:
        st.info("No reports yet - run the pipeline.")
    else:
        f = st.selectbox("Report", files, format_func=lambda x: x.name)
        st.markdown(f.read_text())
