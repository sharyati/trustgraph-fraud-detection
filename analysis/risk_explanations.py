"""Transparent, rule-based explanations generated from the account's ACTUAL feature values.

An indicator is reported when the account is extreme relative to the population (>= 95th or <= 5th percentile) - the text
quotes the value and its percentile. Random-Forest feature importance is global and is NOT used to claim a causal reason
for one account's score. Output is decision support: a human reviewer must always make the final call.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

# feature, direction ("high"/"low"), template
RULES = [
    ("avg_interactions_per_day", "high", "Interaction frequency of {v:.1f}/day is higher than {p:.0%} of accounts"),
    ("repeated_target_pct", "high", "{v:.0%} of its interactions target accounts it has engaged repeatedly"),
    ("interval_cv_short", "low", "Very regular interaction timing (interval variation {v:.2f}; 1.0 is random)"),
    ("short_gap_ratio", "high", "{v:.0%} of its interactions follow the previous one within 5 minutes"),
    ("max_events_10min", "high", "Up to {v:.0f} interactions within a single 10-minute window"),
    ("unusual_hours_pct", "high", "{v:.0%} of activity happens between 00:00 and 05:00"),
    ("active_hours_count", "high", "Active in {v:.0f} different hours of the day (round-the-clock activity)"),
    ("follower_following_ratio", "low", "Follower-to-following ratio of {v:.2f} is lower than {q:.0%} of accounts"),
    ("account_age_days", "low", "Recently created account ({v:.0f} days old)"),
    ("profile_completeness", "low", "Incomplete profile (completeness {v:.0%})"),
    ("mention_share", "high", "{v:.0%} of its interactions are mentions (spam-like pattern)"),
    ("neighbourhood_overlap", "high", "Neighbourhood overlaps unusually strongly with its neighbours' neighbourhoods ({v:.2f})"),
    ("clustering_coefficient", "high", "Tightly interlinked neighbourhood (clustering {v:.2f})"),
    ("suspicious_neighbour_ratio", "high", "{v:.0%} of its neighbours are flagged by the anomaly model"),
    ("neighbour_timing_similarity", "high", "Activity timing is unusually similar to its connected accounts ({v:.2f})"),
    ("betweenness_centrality", "high", "Unusually high betweenness centrality ({v:.4f}) - sits between many accounts"),
    ("pagerank", "high", "High PageRank ({v:.5f}) relative to the network"),
]

ACTIONS = {
    "Low": "No action needed - routine monitoring only.",
    "Moderate": "Monitor the account.",
    "Elevated": "Review recent interactions.",
    "High": "Investigate connected accounts and the associated community.",
    "Critical": "Escalate for human review (no automatic action).",
}


def _percentiles(features: pd.DataFrame) -> pd.DataFrame:
    return features[[r[0] for r in RULES]].rank(pct=True)


def build_explanations(features: pd.DataFrame, scores: pd.DataFrame, coordination: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Return DataFrame(risk_reasons, recommended_action) indexed like `features`."""
    pct = _percentiles(features)
    coord = coordination.set_index("user_id")
    reasons, actions = [], []
    for uid in features.index:
        items = []
        s = scores.loc[uid]
        if s.get("suspicious_probability", 0) >= 0.5:
            items.append((1.0, f"Supervised model gives a suspicious probability of {s['suspicious_probability']:.0%}"))
        if s.get("anomaly_score", 0) >= 0.6:
            items.append((0.99, f"Isolation Forest ranks it among the most unusual accounts (anomaly score {s['anomaly_score']:.2f})"))
        c = coord.loc[uid] if uid in coord.index else None
        if c is not None and c.coordination_score >= 0.3:
            items.append((0.995, f"Member of coordination group {c.coordination_group_id or 'n/a'} with {int(c.n_partners)} coordinated partner(s) "
                                 f"(coordination score {c.coordination_score:.2f})"))
        if s.get("community_suspicion", 0) >= 0.25:
            items.append((0.9, f"Its community has a high share of likely-suspicious members (community suspicion {s['community_suspicion']:.2f})"))
        f = features.loc[uid]
        for feat, direction, tmpl in RULES:
            p = pct.at[uid, feat]
            ext = p if direction == "high" else 1 - p
            if ext >= 0.95 and not (direction == "high" and f[feat] == 0) and not (feat == "interval_cv_short" and f[feat] >= 1.0):
                items.append((ext, tmpl.format(v=f[feat], p=p, q=p)))
        items.sort(key=lambda x: -x[0])
        reasons.append(" | ".join(t for _, t in items[:top_n]) if items else "No strong risk indicators")
        a = ACTIONS[s["risk_level"]]
        if c is not None and c.coordination_group_id:
            a += f" Review coordination group {c.coordination_group_id}."
        actions.append(a)
    return pd.DataFrame({"risk_reasons": reasons, "recommended_action": actions}, index=features.index)
