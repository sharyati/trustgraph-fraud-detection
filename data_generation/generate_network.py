"""Follow-graph generation and planting of coordinated groups.

Normal structure: users belong to hidden interest communities; most follows stay inside a community and
target popular accounts (preferential attachment). Many follows are reciprocated.
Suspicious structure (deliberately imperfect): bots/spam/fakes "spray" follows globally; planted groups follow
each other with *moderate* probability and share a set of promoted target accounts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_TYPE = {"coordinated": "engagement_ring", "bot": "bot_network", "fake": "fake_account_farm", "spam": "spam_cluster"}
CAMPAIGN_TYPE = {"engagement_ring": "Artificial Engagement Ring", "bot_network": "Automated Amplification",
                 "fake_account_farm": "Fake Follower Farm", "spam_cluster": "Spam Wave"}
CAMPAIGN_DESC = {
    "engagement_ring": "Fictional campaign: a ring of human-operated accounts trade likes/comments on promoted posts.",
    "bot_network": "Fictional campaign: scripted accounts amplify promoted posts within seconds of publication.",
    "fake_account_farm": "Fictional campaign: freshly registered accounts inflate follower and like counts.",
    "spam_cluster": "Fictional campaign: spam accounts flood promoted posts with mentions and links.",
}
P_INTERNAL = {"coordinated": 0.30, "bot": 0.15, "fake": 0.45, "spam": 0.10}       # follow prob. inside a group
P_TARGET = {"coordinated": (0.5, 0.8), "bot": (0.6, 0.9), "fake": (0.7, 0.95), "spam": (0.4, 0.7)}


def plan_groups(users: pd.DataFrame, n_groups: int, rng: np.random.Generator) -> list[dict]:
    """Choose planted coordinated groups. ~80% of each suspicious type is grouped, the rest are 'lone wolves'."""
    types = ["coordinated", "bot", "fake", "spam"]
    atype = users.account_type.to_numpy()
    pools = {t: rng.permutation(np.where(atype == t)[0]) for t in types}
    groupable = {t: pools[t][: int(len(pools[t]) * 0.8)] for t in types}
    total = max(1, sum(len(v) for v in groupable.values()))
    alloc = {t: int(min(len(groupable[t]) // 5, round(n_groups * len(groupable[t]) / total))) for t in types}
    for t in types:                                   # make sure every type with enough accounts gets a group
        if alloc[t] == 0 and len(groupable[t]) >= 5:
            alloc[t] = 1
    target_pool = np.where((atype == "normal") & (users.account_age_days.to_numpy() >= 100))[0]
    groups, k = [], 0
    for t in types:
        if alloc[t] == 0:
            continue
        for chunk in np.array_split(groupable[t], alloc[t]):
            k += 1
            n_t = int(min(rng.integers(10, 26), len(target_pool)))
            groups.append(dict(
                group_id=f"GRP_{k:03d}", campaign_id=f"CMP_{k:03d}", group_type=GROUP_TYPE[t], account_type=t,
                members=chunk.tolist(), targets=rng.choice(target_pool, n_t, replace=False).tolist()))
    return groups


def plan_cliques(users: pd.DataFrame, n_cliques: int, rng: np.random.Generator) -> list[list[int]]:
    """Decoys: tight friend groups of NORMAL users who follow each other and react to each other's posts within minutes.
    They legitimately look 'coordinated' and make false positives possible."""
    comm = users["_community"].to_numpy()
    ok = (users.account_type == "normal").to_numpy() & (users.account_age_days.to_numpy() >= 100)
    cliques, used = [], set()
    for _ in range(n_cliques):
        c = rng.choice(np.unique(comm[ok]))
        pool = [i for i in np.where(ok & (comm == c))[0] if i not in used]
        if len(pool) < 5:
            continue
        m = rng.choice(pool, int(min(len(pool), rng.integers(5, 9))), replace=False).tolist()
        used.update(m)
        cliques.append(m)
    return cliques


def generate_follows(users, groups, n_follows, rng, obs_start, obs_end, cliques=()) -> pd.DataFrame:
    n = len(users)
    day = 86400.0
    created_d = ((users.account_created_at - obs_start).dt.total_seconds() / day).to_numpy()
    window = (obs_end - obs_start).total_seconds() / day
    pop = (users.follower_count.to_numpy() + 1.0) ** 0.8
    comm = users["_community"].to_numpy()
    atype = users.account_type.to_numpy()

    # ---- planted group edges --------------------------------------------------------------------------------
    g_src, g_tgt = [], []
    for g in groups:
        m, t = np.array(g["members"]), np.array(g["targets"])
        mat = rng.random((len(m), len(m))) < P_INTERNAL[g["account_type"]]
        np.fill_diagonal(mat, False)
        a, b = np.nonzero(mat)
        g_src.append(m[a]); g_tgt.append(m[b])
        mat = rng.random((len(m), len(t))) < rng.uniform(*P_TARGET[g["account_type"]])
        a, b = np.nonzero(mat)
        g_src.append(m[a]); g_tgt.append(t[b])
    n_group_only = len(g_src)
    for m in cliques:                                   # friends follow each other (not flagged as 'group' for timestamps)
        m = np.array(m)
        mat = rng.random((len(m), len(m))) < 0.8
        np.fill_diagonal(mat, False)
        a, b = np.nonzero(mat)
        g_src.append(m[a]); g_tgt.append(m[b])
    g_src = np.concatenate(g_src) if g_src else np.array([], dtype=int)
    g_tgt = np.concatenate(g_tgt) if g_tgt else np.array([], dtype=int)

    # ---- background follows ---------------------------------------------------------------------------------
    n_base = max(n_follows - len(g_src), n)
    w = np.minimum(users.following_count.to_numpy(), 3000.0) ** 0.7
    deg = np.minimum(rng.multinomial(n_base, w / w.sum()), 300)
    comm_members = {c: np.where(comm == c)[0] for c in np.unique(comm)}
    comm_cum = {c: np.cumsum(pop[idx]) for c, idx in comm_members.items()}
    gcum = np.cumsum(pop)
    spray = np.isin(atype, ["bot", "spam", "fake"])
    src_l, tgt_l = [], []
    for i in range(n):
        d = int(deg[i])
        if d == 0:
            continue
        inside = rng.random(d) < (0.12 if spray[i] else 0.72)
        k_in = int(inside.sum())
        tgt = np.empty(d, dtype=int)
        if k_in:
            idx, cum = comm_members[comm[i]], comm_cum[comm[i]]
            tgt[inside] = idx[np.searchsorted(cum, rng.random(k_in) * cum[-1])]
        if d - k_in:
            tgt[~inside] = np.minimum(np.searchsorted(gcum, rng.random(d - k_in) * gcum[-1]), n - 1)
        src_l.append(np.full(d, i)); tgt_l.append(tgt)
    src = np.concatenate(src_l + [g_src]); tgt = np.concatenate(tgt_l + [g_tgt])
    is_group = np.concatenate([np.zeros(len(src) - len(g_src), bool), np.arange(len(g_src)) < n_group_only])
    ftype = np.where(rng.random(len(src)) < 0.12, "suggested", "standard").astype(object)

    # reciprocity: ~30% of in-community follows between 'natural-looking' accounts are followed back
    natural = ~spray
    cand = (~is_group) & natural[src] & natural[tgt] & (comm[src] == comm[tgt])
    back = cand & (rng.random(len(src)) < 0.30)
    src = np.concatenate([src, tgt[back]]); tgt2 = np.concatenate([tgt, src[: len(back)][back]])
    is_group = np.concatenate([is_group, np.zeros(int(back.sum()), bool)])
    ftype = np.concatenate([ftype, np.full(int(back.sum()), "follow_back", dtype=object)])
    tgt = tgt2

    edges = pd.DataFrame({"s": src, "t": tgt, "g": is_group, "ft": ftype})
    edges = edges[edges.s != edges.t].drop_duplicates(subset=["s", "t"]).reset_index(drop=True)
    s, t, g = edges.s.to_numpy(), edges.t.to_numpy(), edges.g.to_numpy()

    # ---- timestamps (always after both accounts exist) ------------------------------------------------------
    hi = np.full(len(s), window - 0.01)
    lo = np.minimum(np.maximum(created_d[s], created_d[t]) + 0.5, hi - 0.01)
    ts = rng.uniform(lo, hi)
    burst = np.isin(atype[s], ["bot", "spam", "fake"]) & ~g          # spray accounts follow soon after creation
    ts = np.where(burst, lo + np.minimum(rng.exponential(25, len(s)), hi - lo), ts)
    ts = np.where(g, np.minimum(lo + rng.uniform(0, 15, len(s)), hi), ts)   # groups form in a short period
    ids = users.user_id.to_numpy()
    return pd.DataFrame({
        "source_user_id": ids[s], "target_user_id": ids[t],
        "follow_timestamp": obs_start + pd.to_timedelta(ts, unit="D"), "follow_type": edges.ft.to_numpy(),
    }).sort_values("follow_timestamp").reset_index(drop=True)
