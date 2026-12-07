"""Cached loading of pipeline outputs for the dashboard. The app NEVER retrains anything: it only reads saved files."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config
from graph.build_graph import build_coordination_graph, build_follow_graph, build_social_graph

REQUIRED = ["account_risk_scores.csv", "account_features.csv", "community_results.csv", "coordination_results.csv"]


def paths() -> config.Paths:
    return config.get_paths()


def results_ready() -> bool:
    p = paths()
    return all((p.processed / f).exists() for f in REQUIRED) and (p.raw / "users.csv").exists() and (p.models / "evaluation_results.json").exists()


def stop_if_missing() -> None:
    if not results_ready():
        st.error("No results found yet. Generate them first (takes under a minute for the dev dataset):")
        st.code("python scripts/run_pipeline.py --size dev", language="bash")
        st.caption(f"Looking in: {paths().base}")
        st.stop()


@st.cache_data(show_spinner="Loading results...")
def load_tables(base: str) -> dict:
    p = config.get_paths(base)
    t = {
        "risk": pd.read_csv(p.processed / "account_risk_scores.csv", index_col=0),
        "features": pd.read_csv(p.processed / "account_features.csv", index_col=0),
        "communities": pd.read_csv(p.processed / "community_results.csv"),
        "membership": pd.read_csv(p.processed / "community_membership.csv"),
        "coord_accounts": pd.read_csv(p.processed / "coordination_results.csv").fillna({"coordination_group_id": "", "top_partners": ""}),
        "users": pd.read_csv(p.raw / "users.csv", parse_dates=["account_created_at"]),
        "follows": pd.read_csv(p.raw / "follows.csv", parse_dates=["follow_timestamp"]),
        "interactions": pd.read_csv(p.raw / "interactions.csv", parse_dates=["interaction_timestamp"]),
        "campaigns": pd.read_csv(p.raw / "campaigns.csv"),
        "eval": json.loads((p.models / "evaluation_results.json").read_text()),
    }
    for name, fname in (("coord_pairs", "coordination_pairs.csv"), ("coord_groups", "coordination_groups.csv"),
                        ("importance", "feature_importance.csv"), ("model_comparison", "model_comparison.csv")):
        f = p.processed / fname
        df = pd.read_csv(f) if f.exists() else pd.DataFrame()
        t[name] = df.fillna("") if name == "coord_groups" else df
    t["risk"]["coordination_group_id"] = t["risk"]["coordination_group_id"].fillna("")
    t["risk"]["risk_reasons"] = t["risk"]["risk_reasons"].fillna("")
    meta = p.processed / "pipeline_metadata.json"
    t["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    return t


@st.cache_resource(show_spinner="Building graphs...")
def load_graphs(base: str):
    """Graphs are rebuilt from the raw CSVs once per session (about a second) and kept in memory."""
    t = load_tables(base)
    follow = build_follow_graph(t["users"], t["follows"])
    social = build_social_graph(t["users"], t["follows"], t["interactions"])
    coord = build_coordination_graph(t["users"], t["coord_pairs"])
    return follow, social, coord


def context() -> dict:
    stop_if_missing()
    base = str(paths().base)
    t = load_tables(base)
    follow, social, coord = load_graphs(base)
    return {**t, "follow_g": follow, "social_g": social, "coord_g": coord}
