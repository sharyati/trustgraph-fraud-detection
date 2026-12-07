"""Account investigation panel (used by the Risk Detection and Network Explorer pages) + report text builders."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from visualization import theme as ui


def _tone(level: str) -> str:
    return "crit" if level in ("High", "Critical") else "warn" if level == "Elevated" else "ok"


def partner_evidence(ctx: dict, uid: str) -> pd.DataFrame:
    p = ctx["coord_pairs"]
    if p is None or not len(p):
        return pd.DataFrame()
    m = p[(p.user_a == uid) | (p.user_b == uid)].copy()
    m["partner"] = m.apply(lambda r: r.user_b if r.user_a == uid else r.user_a, axis=1)
    m["username"] = m.partner.map(ctx["risk"].username)
    return m[["partner", "username", "target_shared", "target_jaccard", "post_shared", "synced_w1", "synced_w5", "synced_w15", "network_jaccard", "pair_score"]]\
        .sort_values("pair_score", ascending=False)


def connections(ctx: dict, uid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    F, risk = ctx["follow_g"], ctx["risk"]
    def frame(nodes):
        d = risk.reindex(list(nodes))[["username", "risk_score", "risk_level", "community_id"]]
        return d.sort_values("risk_score", ascending=False).reset_index()
    incoming = frame(F.predecessors(uid)) if uid in F else pd.DataFrame()
    outgoing = frame(F.successors(uid)) if uid in F else pd.DataFrame()
    return incoming, outgoing


def render_account_panel(ctx: dict, uid: str) -> None:
    risk, feats = ctx["risk"], ctx["features"]
    r, f = risk.loc[uid], feats.loc[uid]
    u = ctx["users"].set_index("user_id").loc[uid]
    ca = ctx["coord_accounts"].set_index("user_id").loc[uid]
    inter = ctx["interactions"]
    st.markdown(f"### {r.username} &nbsp; <small style='color:#8fa3c2'>{uid}</small> &nbsp; {ui.pill(r.risk_level)}", unsafe_allow_html=True)
    ui.kpi_row([("Risk score", f"{r.risk_score:.0f}/100", "investigation priority", _tone(r.risk_level)),
                ("Suspicious probability", f"{r.suspicious_probability:.0%}", "out-of-fold Random Forest", "ok"),
                ("Anomaly score", f"{r.anomaly_score:.2f}", "Isolation Forest, 0-1", "ok"),
                ("Coordination score", f"{r.coordination_score:.2f}", r.coordination_group_id or "no group", "warn" if r.coordination_score >= 0.3 else "ok")])
    t1, t2, t3, t4, t5, t6 = st.tabs(["Profile", "Network", "Behaviour", "Coordination", "Explanation & actions", "Connections & history"])
    with t1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Account created", str(u.account_created_at.date())); c1.metric("Account age (days)", f"{int(u.account_age_days):,}")
        c2.metric("Followers", f"{int(u.follower_count):,}"); c2.metric("Following", f"{int(u.following_count):,}")
        c3.metric("Posts", f"{int(u.post_count):,}"); c3.metric("Profile completeness", f"{u.profile_completeness:.0%}")
        st.caption(f"Verified: {'yes' if u.verified_status else 'no'} - Bio length: {int(u.bio_length)} chars")
    with t2:
        c1, c2, c3 = st.columns(3)
        c1.metric("Degree centrality", f"{f.degree_centrality:.4f}"); c1.metric("PageRank", f"{f.pagerank:.5f}")
        c2.metric("Clustering coefficient", f"{f.clustering_coefficient:.2f}"); c2.metric("Betweenness (approx.)", f"{f.betweenness_centrality:.4f}")
        c3.metric("Community", f"{int(f.community_id)} ({int(f.community_size)} accounts)")
        c3.metric("Suspicious neighbours", f"{f.suspicious_neighbour_ratio * f.neighbour_count:.0f} of {int(f.neighbour_count)}")
        st.caption("Suspicious neighbours = neighbours flagged by the unsupervised Isolation Forest (no labels involved).")
    with t3:
        c1, c2, c3 = st.columns(3)
        c1.metric("Interactions / day", f"{f.avg_interactions_per_day:.2f}"); c1.metric("Total interactions", f"{int(f.interaction_count):,}")
        c2.metric("Repeated-target share", f"{f.repeated_target_pct:.0%}"); c2.metric("Unique targets", f"{int(f.unique_targets):,}")
        c3.metric("Timing regularity (1 = random)", f"{f.interval_cv_short:.2f}"); c3.metric("Max events in 10 min", f"{f.max_events_10min:.0f}")
        st.caption(f"Active in {int(f.active_hours_count)} hours of the day - {f.unusual_hours_pct:.0%} of activity between 00:00 and 05:00 - "
                   f"timing similarity with neighbours {f.neighbour_timing_similarity:.2f}")
    with t4:
        if ca.coordination_group_id:
            g = ctx["coord_groups"]
            row = g[g.group_id == ca.coordination_group_id]
            st.markdown(f"**Group {ca.coordination_group_id}** - {int(ca.group_size)} accounts, {int(ca.n_partners)} direct partners.")
            if len(row):
                st.write(row.iloc[0].explanation)
        else:
            st.info("This account has no coordination partners under the current thresholds.")
        ev = partner_evidence(ctx, uid)
        if len(ev):
            ui.table(ev.round(3), key=f"ev_{uid}", hide_index=True)
            st.caption("Per partner: shared interaction targets, Jaccard overlap, posts engaged by both, and posts engaged within 1/5/15 minutes of each other.")
        mine = inter[inter.source_user_id == uid].target_user_id.value_counts()
        if len(mine):
            st.markdown("**Most engaged targets**")
            ui.table(mine.head(8).rename("interactions").to_frame().join(ctx["risk"].username).reset_index().rename(columns={"index": "target", "target_user_id": "target"}),
                     key=f"tg_{uid}", hide_index=True)
    with t5:
        st.markdown("**Why this score?**")
        for reason in str(r.risk_reasons).split(" | "):
            st.markdown(f"- {reason}")
        st.markdown(f"**Suggested action:** {r.recommended_action}")
        comp = pd.DataFrame({"component": ["supervised", "anomaly", "coordination", "community", "behaviour"],
                             "value (0-1)": [r.c_supervised, r.c_anomaly, r.c_coordination, r.c_community, r.c_behaviour],
                             "weight": [config.RISK_WEIGHTS[k] for k in ("supervised", "anomaly", "coordination", "community", "behaviour")]})
        comp["points"] = (comp["value (0-1)"] * comp.weight * 100).round(1)
        ui.table(comp, key=f"comp_{uid}", hide_index=True)
        ui.note("Decision support only. Scores prioritise human review and are not proof of misconduct. "
                "TrustGraph never suspends or bans accounts automatically.", warn=True)
    with t6:
        inc, out = connections(ctx, uid)
        c1, c2 = st.columns(2)
        c1.markdown(f"**Incoming follows ({len(inc)})**"); ui.table(inc.head(50), key=f"in_{uid}", hide_index=True)
        c2.markdown(f"**Outgoing follows ({len(out)})**"); ui.table(out.head(50), key=f"out_{uid}", hide_index=True)
        hist = inter[inter.source_user_id == uid].sort_values("interaction_timestamp", ascending=False)
        st.markdown(f"**Interaction history ({len(hist):,} events, latest 100)**")
        ui.table(hist[["interaction_timestamp", "interaction_type", "target_user_id", "post_id"]].head(100), key=f"hist_{uid}", hide_index=True)


def account_report_markdown(ctx: dict, uid: str) -> str:
    r, f = ctx["risk"].loc[uid], ctx["features"].loc[uid]
    u = ctx["users"].set_index("user_id").loc[uid]
    ev = partner_evidence(ctx, uid)
    md = [f"# Account Investigation Report - {r.username} ({uid})", "",
          "> Decision-support output from a synthetic-data simulation. Human review is mandatory; no automatic action should be taken.", "",
          f"- **Risk score:** {r.risk_score:.1f}/100 - **{r.risk_level}**", f"- **Suspicious probability (out-of-fold RF):** {r.suspicious_probability:.1%}",
          f"- **Isolation Forest anomaly score:** {r.anomaly_score:.3f}", f"- **Coordination score:** {r.coordination_score:.3f} ({r.coordination_group_id or 'no group'})",
          f"- **Community:** {int(f.community_id)} ({int(f.community_size)} accounts)", "",
          "## Profile", f"- Created: {u.account_created_at.date()} ({int(u.account_age_days)} days)", f"- Followers / following: {int(u.follower_count):,} / {int(u.following_count):,}",
          f"- Posts: {int(u.post_count):,} - profile completeness {u.profile_completeness:.0%}", "",
          "## Network intelligence", f"- Degree centrality {f.degree_centrality:.4f}, PageRank {f.pagerank:.5f}, clustering {f.clustering_coefficient:.2f}",
          f"- Suspicious neighbours: {f.suspicious_neighbour_ratio * f.neighbour_count:.0f} of {int(f.neighbour_count)}", "",
          "## Behaviour intelligence", f"- {f.avg_interactions_per_day:.2f} interactions/day ({int(f.interaction_count):,} total)",
          f"- Repeated-target share {f.repeated_target_pct:.0%}; timing regularity {f.interval_cv_short:.2f} (1.0 = random)", "",
          "## Why was this account scored this way?"] + [f"- {x}" for x in str(r.risk_reasons).split(" | ")] + ["", f"## Recommended action", r.recommended_action, ""]
    if len(ev):
        md += ["## Coordination evidence", ev.round(3).to_markdown(index=False), ""]
    md += ["## Limitations", "Scores come from synthetic data and heuristic thresholds; they are not calibrated probabilities."]
    return "\n".join(md)


def community_report_markdown(ctx: dict, cid: int) -> str:
    c = ctx["communities"].set_index("community_id").loc[cid]
    mem = ctx["risk"][ctx["risk"].community_id == cid].sort_values("risk_score", ascending=False)
    md = [f"# Community Investigation Report - community {cid}", "",
          "> Dense or tightly connected communities are not automatically suspicious. Human review is mandatory.", "",
          f"- **Members:** {int(c['size'])}", f"- **Internal density:** {c.internal_density:.3f}", f"- **Internal interaction ratio:** {c.internal_interaction_ratio:.0%}",
          f"- **Elevated+ members:** {int(c.flagged_accounts)} ({c.flagged_pct:.0%})", f"- **Members in coordination groups:** {int(c.coordinated_accounts)}",
          f"- **Average risk score:** {c.avg_risk_score:.1f}", f"- **Review priority:** {c.review_priority:.2f}", "", f"**Why investigate:** {c.why_investigate}", "",
          "## Highest-risk members",
          mem.head(15)[["username", "risk_score", "risk_level", "coordination_group_id", "recommended_action"]].to_markdown()]
    return "\n".join(md)
