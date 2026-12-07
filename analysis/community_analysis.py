"""Community-level analysis. A dense community is NOT automatically fraudulent - we report density next to model-based
signals and only flag communities that show several independent indicators.

Ground-truth suspicious share is added for *retrospective evaluation only* and is never used to form or rank communities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def analyse_communities(users: pd.DataFrame, communities: pd.DataFrame, social_edges: pd.DataFrame, interactions: pd.DataFrame,
                        scores: pd.DataFrame, coordination_accounts: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """social_edges: DataFrame(a, b) of undirected social-graph edges. scores: indexed by user_id with
    suspicious_probability, risk_score, eval_is_suspicious."""
    cm = communities.set_index("user_id").community_id
    size = communities.groupby("community_id").size()
    a_c, b_c = social_edges.a.map(cm), social_edges.b.map(cm)
    internal_edges = social_edges[a_c == b_c].groupby(a_c[a_c == b_c]).size().reindex(size.index).fillna(0)
    possible = size * (size - 1) / 2
    density = (internal_edges / possible.replace(0, np.nan)).fillna(0.0)

    s_c, t_c = interactions.source_user_id.map(cm), interactions.target_user_id.map(cm)
    inside = s_c == t_c
    int_in = inside.groupby(s_c).sum().reindex(size.index).fillna(0)
    int_tot = interactions.groupby(s_c).size().reindex(size.index).fillna(0)
    int_out = int_tot - int_in

    sc = scores.drop(columns=["community_id"], errors="ignore").join(cm.rename("community_id"))
    g = sc.groupby("community_id")
    ca = coordination_accounts.set_index("user_id").join(cm.rename("community_id"))
    out = pd.DataFrame({
        "community_id": size.index, "size": size.values,
        "internal_density": density.values,
        "internal_interactions": int_in.values, "external_interactions": int_out.values,
        "internal_interaction_ratio": (int_in / int_tot.replace(0, np.nan)).fillna(0).values,
        "avg_risk_score": g.risk_score.mean().reindex(size.index).values,
        "mean_suspicious_probability": g.suspicious_probability.mean().reindex(size.index).values,
        "flagged_accounts": g.apply(lambda d: int((d.risk_score >= 50).sum())).reindex(size.index).values,
        "coordinated_accounts": ca.groupby("community_id").apply(lambda d: int((d.coordination_score >= 0.3).sum())).reindex(size.index).fillna(0).values,
        "avg_shared_target_ratio": features.groupby(cm).shared_target_ratio.mean().reindex(size.index).values,
    })
    out["flagged_pct"] = out.flagged_accounts / out["size"]
    out["coordinated_pct"] = out.coordinated_accounts / out["size"]
    out["gt_suspicious_accounts"] = g.eval_is_suspicious.sum().reindex(size.index).astype(int).values     # evaluation only
    out["gt_suspicious_pct"] = out.gt_suspicious_accounts / out["size"]                                      # evaluation only
    # review priority = ENRICHMENT relative to the platform-wide base rate (a 200-person community with 8 flagged accounts is
    # notable even though that is only 4%). Components saturate at 5x the platform rate; tiny communities (<3) are ignored.
    base_flag = max(float((scores.risk_score >= 50).mean()), 1e-4)
    base_coord = max(float((coordination_accounts.coordination_score >= 0.3).mean()), 1e-4)
    base_risk = max(float(scores.risk_score.mean()), 1e-4)
    out["flag_enrichment"] = out.flagged_pct / base_flag
    out["coord_enrichment"] = out.coordinated_pct / base_coord
    sat = lambda x: ((x - 1) / 4).clip(0, 1)
    out["review_priority"] = (0.4 * sat(out.flag_enrichment) + 0.3 * sat(out.coord_enrichment)
                              + 0.2 * sat(out.avg_risk_score / base_risk) + 0.1 * out.internal_interaction_ratio) * (out["size"] >= 3)
    out["suspicious_community"] = (out.review_priority >= 0.40) & (out.flagged_accounts >= 3)
    out["why_investigate"] = [_why(r) for r in out.itertuples()]
    return out.sort_values("review_priority", ascending=False).reset_index(drop=True)


def _why(r) -> str:
    bits = []
    if r.flagged_accounts >= 2:
        bits.append(f"{r.flagged_accounts} of {r.size} members ({r.flagged_pct:.1%}) have Elevated+ risk, {r.flag_enrichment:.1f}x the platform rate")
    if r.coordinated_accounts >= 2:
        bits.append(f"{r.coordinated_accounts} members belong to coordination groups ({r.coord_enrichment:.1f}x the platform rate)")
    if r.internal_interaction_ratio >= 0.7 and r.size >= 10:
        bits.append(f"{r.internal_interaction_ratio:.0%} of members' interactions stay inside the community")
    if not bits:
        return "No unusual indicators. Density alone is not evidence of misbehaviour."
    return "; ".join(bits) + ". Dense communities can be genuine friend groups - verify with human review."
