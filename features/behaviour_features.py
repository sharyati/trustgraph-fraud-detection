"""Behavioural (non-graph) features: profile + what the account does."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features.temporal_features import hour_histogram
from graph.graph_utils import safe_div


def compute_behaviour_features(users: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    ids = users.user_id.to_numpy()
    n = len(ids)
    u = users.set_index("user_id")
    f = pd.DataFrame(index=pd.Index(ids, name="user_id"))
    f["account_age_days"] = u.account_age_days
    f["follower_count"] = u.follower_count
    f["following_count"] = u.following_count
    f["follower_following_ratio"] = safe_div(u.follower_count.to_numpy(), u.following_count.to_numpy())   # 0 if following == 0
    f["post_count"] = u.post_count
    f["profile_completeness"] = u.profile_completeness
    f["verified_status"] = u.verified_status.astype(int)
    f["bio_length"] = u.bio_length

    pos = pd.Index(ids).get_indexer(interactions.source_user_id) if len(interactions) else np.array([], dtype=int)
    cnt = np.bincount(pos[pos >= 0], minlength=n).astype(float)
    f["interaction_count"] = cnt
    observed_days = np.clip(f.account_age_days.to_numpy(), 1, config.WINDOW_DAYS)   # a 10-day-old account only had 10 days
    f["avg_interactions_per_day"] = cnt / observed_days

    uniq = np.zeros(n); rep = np.zeros(n)
    if len(interactions):
        pc = interactions.groupby(["source_user_id", "target_user_id"]).size().reset_index(name="c")
        p2 = pd.Index(ids).get_indexer(pc.source_user_id)
        uniq = np.bincount(p2, minlength=n).astype(float)
        rep = np.bincount(p2, weights=np.where(pc.c >= 2, pc.c, 0), minlength=n)   # events aimed at repeated targets
    f["unique_targets"] = uniq
    f["repeated_target_pct"] = safe_div(rep, cnt)

    H = hour_histogram(ids, interactions)
    tot = H.sum(1)
    f["active_hours_count"] = (H > 0).sum(1)
    p = np.divide(H, tot[:, None], out=np.zeros_like(H), where=tot[:, None] > 0)
    f["hour_concentration"] = (p ** 2).sum(1)             # Herfindahl index: 1 = one hour only, ~0.04 = uniform 24h

    for t, col in (("comment", "comment_share"), ("mention", "mention_share")):
        c = np.zeros(n)
        if len(interactions):
            sel = interactions.interaction_type == t
            c = np.bincount(pd.Index(ids).get_indexer(interactions.source_user_id[sel]), minlength=n).astype(float)
        f[col] = safe_div(c, cnt)
    return f
