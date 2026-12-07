"""Plotly chart builders (pure functions: DataFrame in, Figure out)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config
from visualization.theme import CYAN, ORANGE, RED, RISK_COLORS, TYPE_COLORS


def risk_histogram(risk: pd.DataFrame) -> go.Figure:
    fig = px.histogram(risk, x="risk_score", nbins=40, color="risk_level", color_discrete_map=RISK_COLORS,
                       category_orders={"risk_level": config.LEVEL_ORDER}, title="Risk score distribution")
    fig.update_yaxes(type="log", title="accounts (log)"); fig.update_xaxes(title="risk score")
    return fig


def account_type_bar(risk: pd.DataFrame) -> go.Figure:
    d = risk.groupby(["eval_account_type", "risk_level"]).size().reset_index(name="accounts")
    fig = px.bar(d, x="eval_account_type", y="accounts", color="risk_level", color_discrete_map=RISK_COLORS,
                 category_orders={"risk_level": config.LEVEL_ORDER}, title="Synthetic account types by risk level (retrospective evaluation)")
    fig.update_yaxes(type="log"); fig.update_xaxes(title="synthetic ground-truth type")
    return fig


def community_size_bar(comm: pd.DataFrame, top: int = 25) -> go.Figure:
    d = comm.sort_values("size", ascending=False).head(top).copy()
    d["community_id"] = d.community_id.astype(str)
    fig = px.bar(d, x="community_id", y="size", color="flagged_pct", color_continuous_scale=["#3b82f6", ORANGE, RED],
                 title=f"Largest {len(d)} communities (colour = share of Elevated+ accounts)")
    fig.update_xaxes(title="community", type="category")
    return fig


def interactions_over_time(inter: pd.DataFrame) -> go.Figure:
    d = inter.assign(day=inter.interaction_timestamp.dt.floor("D")).groupby(["day", "interaction_type"]).size().reset_index(name="n")
    fig = px.area(d, x="day", y="n", color="interaction_type", title="Interactions per day")
    fig.update_xaxes(title=""); fig.update_yaxes(title="interactions")
    return fig


def interaction_types(inter: pd.DataFrame) -> go.Figure:
    d = inter.interaction_type.value_counts().reset_index()
    d.columns = ["type", "count"]
    return px.bar(d, x="type", y="count", color="type", title="Interaction types")


def type_box(df: pd.DataFrame, col: str, title: str, log: bool = False) -> go.Figure:
    fig = px.box(df, x="eval_account_type", y=col, color="eval_account_type", color_discrete_map=TYPE_COLORS, points=False,
                 category_orders={"eval_account_type": config.ACCOUNT_TYPES}, title=title)
    fig.update_xaxes(title="synthetic type (retrospective)"); fig.update_layout(showlegend=False)
    if log:
        fig.update_yaxes(type="log")
    return fig


def hour_profile(inter: pd.DataFrame, labels: pd.Series) -> go.Figure:
    d = inter.assign(hour=inter.interaction_timestamp.dt.hour, group=inter.source_user_id.map(labels))
    d = d.groupby(["group", "hour"]).size().reset_index(name="n")
    d["share"] = d.n / d.groupby("group").n.transform("sum")
    return px.line(d, x="hour", y="share", color="group", title="Interactions by hour of day (share of each group's activity)",
                   color_discrete_map={"normal": "#3b82f6", "suspicious": RED})


def confusion_heatmap(cm, title: str) -> go.Figure:
    z = np.array(cm)
    fig = go.Figure(go.Heatmap(z=z, x=["Pred normal", "Pred suspicious"], y=["Actual normal", "Actual suspicious"],
                               text=z, texttemplate="%{text}", colorscale=[[0, "#121c33"], [1, CYAN]], showscale=False))
    fig.update_layout(title=title, yaxis_autorange="reversed", height=320)
    return fig


def curves(models: dict, kind: str) -> go.Figure:
    fig = go.Figure()
    for name, m in models.items():
        c = m.get(f"{kind}_curve")
        if not c:
            continue
        x, y = (c["fpr"], c["tpr"]) if kind == "roc" else (c["recall"], c["precision"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{name} ({'AUC' if kind == 'roc' else 'AP'} {m['roc_auc' if kind == 'roc' else 'pr_auc']:.3f})"))
    if kind == "roc":
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#475a7a"), name="chance"))
    fig.update_layout(title="ROC curve" if kind == "roc" else "Precision-recall curve",
                      xaxis_title="False positive rate" if kind == "roc" else "Recall",
                      yaxis_title="True positive rate" if kind == "roc" else "Precision", legend=dict(orientation="h", y=-0.25))
    return fig


def metric_bars(models: dict) -> go.Figure:
    rows = [dict(model=k, metric=m, value=v[m]) for k, v in models.items() for m in ("precision", "recall", "f1", "roc_auc", "pr_auc")]
    return px.bar(pd.DataFrame(rows), x="metric", y="value", color="model", barmode="group", title="Model comparison (held-out accounts)",
                  range_y=[0, 1.05])


def importance_bar(imp: pd.DataFrame, top: int = 15) -> go.Figure:
    d = imp.sort_values("permutation_importance", ascending=False).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=d.permutation_importance, y=d.feature, orientation="h", marker_color=CYAN,
                           error_x=dict(type="data", array=d.permutation_std)))
    fig.update_layout(title="Permutation importance (drop in PR-AUC when the feature is shuffled)", height=480)
    return fig
