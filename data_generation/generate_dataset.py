"""Generate the six raw CSV files for the SocialSphere simulation.

Usage:
    python -m data_generation.generate_dataset --size dev
    python -m data_generation.generate_dataset --size full --seed 7 --output-dir ~/trustgraph_out
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from data_generation.generate_interactions import generate_interactions
from data_generation.generate_network import generate_follows, plan_cliques, plan_groups
from data_generation.generate_users import generate_users

USER_COLUMNS = ["user_id", "username", "account_created_at", "account_age_days", "follower_count", "following_count",
                "post_count", "profile_completeness", "verified_status", "account_type", "activity_score",
                "average_daily_interactions", "active_hours", "bio_length", "is_synthetic_suspicious"]


def generate_dataset(size: str = "dev", seed: int = config.DEFAULT_SEED, paths: config.Paths | None = None,
                     save: bool = True, **overrides) -> dict[str, pd.DataFrame]:
    """Build users/follows/interactions/posts/campaigns/ground_truth_groups. Reproducible for a given seed."""
    cfg = {**config.PRESETS[size], **overrides}
    rng = np.random.default_rng(seed)
    obs_end = pd.Timestamp(config.OBS_END)
    obs_start = obs_end - pd.Timedelta(days=config.WINDOW_DAYS)

    users = generate_users(cfg["n_users"], cfg["n_suspicious"], rng, obs_end)
    groups = plan_groups(users, cfg["n_groups"], rng)
    cliques = plan_cliques(users, max(2, int(0.8 * len(groups))), rng)     # benign look-alikes (not in ground truth)
    follows = generate_follows(users, groups, cfg["n_follows"], rng, obs_start, obs_end, cliques)
    interactions, posts, campaigns = generate_interactions(users, follows, groups, cfg["n_interactions"], rng, obs_start, obs_end, cliques)

    # ---- columns that are *derived from behaviour* are filled in after the events exist -----------------------
    n = len(users)
    pos = pd.Index(users.user_id).get_indexer(interactions.source_user_id)
    n_int = np.bincount(pos, minlength=n)
    hours = interactions.interaction_timestamp.dt.hour.to_numpy()
    seen = np.zeros((n, 24), dtype=bool)
    seen[pos, hours] = True
    window_posts = np.bincount(pd.Index(users.user_id).get_indexer(posts.creator_user_id), minlength=n)
    hist = rng.poisson(np.maximum(users.account_age_days.to_numpy() - config.WINDOW_DAYS, 0) * users["_post_rate"].to_numpy() / config.WINDOW_DAYS)
    users["post_count"] = window_posts + hist
    users["average_daily_interactions"] = np.round(n_int / config.WINDOW_DAYS, 4)
    users["active_hours"] = seen.sum(1)
    users["activity_score"] = np.round(pd.Series(n_int + 0.5 * window_posts).rank(pct=True).to_numpy() * 100, 2)
    users["is_synthetic_suspicious"] = (users.account_type != "normal").astype(int)

    truth = pd.DataFrame([dict(group_id=g["group_id"], user_id=u, group_type=g["group_type"],
                               synthetic_campaign_id=g["campaign_id"])
                          for g in groups for u in users.user_id.to_numpy()[g["members"]]],
                         columns=["group_id", "user_id", "group_type", "synthetic_campaign_id"])
    out = {"users": users[USER_COLUMNS], "follows": follows, "interactions": interactions, "posts": posts,
           "campaigns": campaigns, "ground_truth_groups": truth}
    if save:
        paths = (paths or config.get_paths()).ensure()
        for name, df in out.items():
            df.to_csv(paths.raw / f"{name}.csv", index=False)
    return out


def load_raw(paths: config.Paths) -> dict[str, pd.DataFrame]:
    """Read the raw CSVs back, parsing timestamps."""
    d = {}
    for name, dates in dict(users=["account_created_at"], follows=["follow_timestamp"], interactions=["interaction_timestamp"],
                            posts=["created_at"], campaigns=["start_time", "end_time"], ground_truth_groups=[]).items():
        d[name] = pd.read_csv(paths.raw / f"{name}.csv", parse_dates=dates)
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", choices=list(config.PRESETS), default="dev")
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    ap.add_argument("--output-dir", default=None)
    a = ap.parse_args()
    paths = config.get_paths(a.output_dir)
    data = generate_dataset(a.size, a.seed, paths)
    for k, v in data.items():
        print(f"{k:22s} {len(v):>8,d} rows")
    print("saved to", paths.raw)
