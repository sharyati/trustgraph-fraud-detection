import pandas as pd
import plotly.express as px
import streamlit as st

from visualization import dashboard_charts as ch, data_access, theme as ui

ui.header("Behaviour Analysis", "How different account populations behave")
ctx = data_access.context()
risk, feats, inter = ctx["risk"], ctx["features"], ctx["interactions"]
ui.note("Comparisons by <b>synthetic account type</b> use ground-truth labels and are a <b>retrospective synthetic evaluation</b> "
        "of what the data generator planted. A real platform would not have these labels.", warn=True)
df = feats.join(risk.eval_account_type)
df["population"] = df.eval_account_type.map(lambda t: "normal" if t == "normal" else "suspicious")

a, b = st.columns(2)
with a:
    ui.plot(ch.type_box(df, "avg_interactions_per_day", "Interaction frequency (per day, log scale)", True), key="b1")
with b:
    ui.plot(ch.hour_profile(inter, df.population), key="b2")
a, b = st.columns(2)
with a:
    ui.plot(ch.type_box(df, "account_age_days", "Account age (days)"), key="b3")
with b:
    d = df.assign(ratio=df.follower_following_ratio.clip(lower=1e-3))
    ui.plot(ch.type_box(d, "ratio", "Follower-to-following ratio (log scale)", True), key="b4")
a, b = st.columns(2)
with a:
    ui.plot(ch.type_box(df, "repeated_target_pct", "Share of interactions with repeated targets"), key="b5")
with b:
    ui.plot(ch.type_box(df, "interval_cv_short", "Timing regularity (robust variation; 1 = random, 0 = clockwork)"), key="b6")
a, b = st.columns(2)
with a:
    ui.plot(ch.type_box(df, "shared_target_ratio", "Shared-target ratio"), key="b7")
with b:
    ui.plot(ch.type_box(df, "max_events_10min", "Most interactions inside any 10-minute window"), key="b8")

st.subheader("Synchronised engagement between accounts")
p = ctx["coord_pairs"]
if len(p):
    t = risk.eval_account_type
    p = p.assign(pair_kind=lambda x: (x.user_a.map(t) != "normal") & (x.user_b.map(t) != "normal"))
    p["pair_kind"] = p.pair_kind.map({True: "both synthetic-suspicious", False: "at least one normal"})
    fig = px.scatter(p, x="target_jaccard", y="synced_w15", color="pair_kind", size="pair_score", opacity=0.7,
                     title="Coordinated pairs: target overlap vs posts engaged within 15 minutes",
                     labels={"synced_w15": "posts engaged within 15 min", "target_jaccard": "shared-target Jaccard"})
    ui.plot(fig, key="b9")
    st.caption("Pairs involving a normal account come from benign look-alikes such as tight friend circles that react to each other's posts.")
else:
    st.info("No coordinated pairs were found.")
