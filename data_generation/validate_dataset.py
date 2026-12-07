"""Data-quality validation. Every check is reported; nothing is silently ignored.

Writes reports/data_quality_report.md and raises DataValidationError if any *critical* check fails
(use `strict=False` to only report).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config


class DataValidationError(RuntimeError):
    pass


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    critical: bool = True


def _chk(name, ok, detail="", critical=True):
    return Check(name, bool(ok), detail if detail else ("OK" if ok else "FAILED"), critical)


def validate_dataset(d: dict[str, pd.DataFrame], report_path=None, strict: bool = True, verbose: bool = True) -> list[Check]:
    u, f, i, p, c, g = (d[k] for k in ("users", "follows", "interactions", "posts", "campaigns", "ground_truth_groups"))
    checks: list[Check] = []
    uid = set(u.user_id)
    obs_end = pd.Timestamp(config.OBS_END)
    obs_start = obs_end - pd.Timedelta(days=config.WINDOW_DAYS)

    checks.append(_chk("Unique user IDs", u.user_id.is_unique, f"{len(u):,} users, {u.user_id.duplicated().sum()} duplicates"))
    checks.append(_chk("Unique usernames", u.username.is_unique, f"{u.username.duplicated().sum()} duplicates"))
    bad = (~f.source_user_id.isin(uid)).sum() + (~f.target_user_id.isin(uid)).sum()
    checks.append(_chk("Follow endpoints exist in users", bad == 0, f"{bad} invalid endpoints"))
    checks.append(_chk("No self-follows", (f.source_user_id != f.target_user_id).all(), f"{(f.source_user_id == f.target_user_id).sum()} self-follows"))
    checks.append(_chk("No duplicate follow edges", not f.duplicated(["source_user_id", "target_user_id"]).any(),
                       f"{f.duplicated(['source_user_id', 'target_user_id']).sum()} duplicates"))
    bad = (~i.source_user_id.isin(uid)).sum() + (~i.target_user_id.isin(uid)).sum()
    checks.append(_chk("Interaction endpoints exist in users", bad == 0, f"{bad} invalid endpoints"))
    checks.append(_chk("Unique interaction IDs", i.interaction_id.is_unique, f"{i.interaction_id.duplicated().sum()} duplicates"))
    bad = (~i.interaction_type.isin(config.INTERACTION_TYPES)).sum()
    checks.append(_chk("Valid interaction types", bad == 0, f"{bad} invalid values"))
    checks.append(_chk("Unique post IDs", p.post_id.is_unique, f"{p.post_id.duplicated().sum()} duplicates"))
    bad = (~i.post_id.isin(set(p.post_id))).sum()
    checks.append(_chk("Interaction posts exist", bad == 0, f"{bad} orphan post references"))
    creator = p.set_index("post_id").creator_user_id
    mism = (i.post_id.map(creator) != i.target_user_id).sum()
    checks.append(_chk("Interaction target == post creator", mism == 0, f"{mism} mismatches"))
    bad = (~p.creator_user_id.isin(uid)).sum()
    checks.append(_chk("Post creators exist", bad == 0, f"{bad} invalid creators"))

    # timestamps
    ts_ok = i.interaction_timestamp.notna().all() and f.follow_timestamp.notna().all() and u.account_created_at.notna().all()
    checks.append(_chk("Timestamps parse (no NaT)", ts_ok))
    inside = i.interaction_timestamp.between(obs_start - pd.Timedelta(minutes=1), obs_end)
    checks.append(_chk("Interactions inside 90-day window", inside.all(), f"{(~inside).sum()} outside"))
    u_unique = u.drop_duplicates("user_id")          # duplicates are reported above; keep later checks from crashing on them
    created = u_unique.set_index("user_id").account_created_at
    early = (i.interaction_timestamp < i.source_user_id.map(created)).sum()
    checks.append(_chk("No interaction before account creation", early == 0, f"{early} violations"))
    early_f = (f.follow_timestamp < f.source_user_id.map(created)).sum() + (f.follow_timestamp < f.target_user_id.map(created)).sum()
    checks.append(_chk("No follow before either account exists", early_f == 0, f"{early_f} violations"))
    pcreated = p.creator_user_id.map(created)
    checks.append(_chk("No post before creator exists", (p.created_at >= pcreated).all(), f"{(p.created_at < pcreated).sum()} violations"))
    pc = i.post_id.map(p.set_index("post_id").created_at)
    checks.append(_chk("No interaction before the post exists", (i.interaction_timestamp >= pc).all(), f"{(i.interaction_timestamp < pc).sum()} violations"))

    # campaigns / ground truth
    cids = set(c.campaign_id)
    used = set(i.campaign_id.dropna())
    checks.append(_chk("Interaction campaign references valid", used <= cids, f"unknown: {sorted(used - cids)[:5]}"))
    checks.append(_chk("Unique campaign IDs", c.campaign_id.is_unique))
    checks.append(_chk("Ground-truth users exist", g.user_id.isin(uid).all(), f"{(~g.user_id.isin(uid)).sum()} unknown users"))
    checks.append(_chk("Ground-truth campaigns exist", g.synthetic_campaign_id.isin(cids).all() if len(g) else True))
    sus = set(u.loc[u.is_synthetic_suspicious == 1, "user_id"])
    checks.append(_chk("Ground-truth group members are labelled suspicious", set(g.user_id) <= sus,
                       f"{len(set(g.user_id) - sus)} members labelled normal"))
    checks.append(_chk("Ground-truth users appear once", g.user_id.is_unique))
    part_ok = True
    gset = g.groupby("synthetic_campaign_id").user_id.apply(set).to_dict()
    for _, r in c.iterrows():
        part_ok &= set(str(r.participating_accounts).split("|")) <= gset.get(r.campaign_id, set())
    checks.append(_chk("Campaign participants belong to the matching ground-truth group", part_ok))
    checks.append(_chk("Label consistent with account_type",
                       ((u.account_type != "normal").astype(int) == u.is_synthetic_suspicious).all()))

    # missing values (campaign_id is legitimately empty for organic interactions)
    miss = {}
    for name, df in d.items():
        cols = df.columns.drop("campaign_id") if name == "interactions" else df.columns
        m = df[cols].isna().sum()
        miss.update({f"{name}.{k}": int(v) for k, v in m.items() if v})
    checks.append(_chk("No unexpected missing values", not miss, str(miss) if miss else "none"))
    nonneg = (u[["follower_count", "following_count", "post_count", "account_age_days"]] >= 0).all().all()
    checks.append(_chk("Counts non-negative", nonneg))
    checks.append(_chk("Profile completeness within [0,1]", u.profile_completeness.between(0, 1).all()))
    checks.append(_chk("Suspicious-account prevalence plausible (1-20%)", 0.01 <= u.is_synthetic_suspicious.mean() <= 0.20,
                       f"{u.is_synthetic_suspicious.mean():.1%}", critical=False))

    failed = [c_ for c_ in checks if not c_.passed]
    if report_path:
        lines = ["# Data Quality Report", "", "_Synthetic SocialSphere dataset - generated automatically by `validate_dataset.py`._", "",
                 f"**Result:** {len(checks) - len(failed)}/{len(checks)} checks passed.", "",
                 "## Dataset sizes", "", "| Table | Rows |", "|---|---|"]
        lines += [f"| {k} | {len(v):,} |" for k, v in d.items()]
        lines += ["", "## Checks", "", "| Check | Status | Detail |", "|---|---|---|"]
        lines += [f"| {c_.name} | {'PASS' if c_.passed else 'FAIL'} | {c_.detail} |" for c_ in checks]
        lines += ["", "## Class balance (synthetic ground truth)", "", u.account_type.value_counts().to_frame("accounts").to_markdown()]
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n")
    if verbose:
        print(f"Data validation: {len(checks) - len(failed)}/{len(checks)} checks passed")
        for c_ in failed:
            print(f"  FAIL  {c_.name}: {c_.detail}")
    if strict and any(c_.critical for c_ in failed):
        raise DataValidationError("; ".join(f"{c_.name}: {c_.detail}" for c_ in failed if c_.critical))
    return checks
