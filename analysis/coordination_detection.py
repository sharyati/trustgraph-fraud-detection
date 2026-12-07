"""Coordinated-behaviour engine (the core of TrustGraph).

Pair-level evidence (for every candidate pair of accounts A, B)
  1. target overlap   Jaccard of the sets of accounts they interact with           (shared_target_analysis)
  2. synchronisation  number of posts both engaged with within 1/5/15 minutes       (synchronization)
  3. repeated posts   number of posts they BOTH engaged with, at any time           (shared_target_analysis)
  4. network overlap  Jaccard of their social-graph neighbourhoods

pair_score = w_target*c_target + w_sync*c_sync + w_post*c_post + w_network*c_network,  each component in [0, 1]
(component = value / reference, capped at 1; references and weights live in config.COORDINATION).

A pair becomes an *edge of the coordination graph* only if pair_score >= edge_score_threshold, at least
`min_evidence` of the three behavioural signals (1-3) pass their candidate filters, AND time-synchronisation is one of them. A single shared celebrity or a
single viral post therefore never creates an edge. Groups = Louvain communities of the coordination graph.
No ground-truth label is used anywhere in this file except in `evaluate_groups` (evaluation only).
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sps

import config
from analysis.shared_target_analysis import build_incidence, pairwise_overlap, rowwise_overlap
from analysis.synchronization import synchronized_pairs

PAIR_COLS = ["user_a", "user_b", "target_shared", "target_jaccard", "post_shared", "synced_w1", "synced_w5", "synced_w15",
             "sync_weighted", "network_jaccard", "evidence", "pair_score"]
GROUP_COLS = ["group_id", "size", "members", "internal_edges", "density", "mean_pair_score", "mean_target_jaccard",
              "mean_synced_posts", "n_common_targets", "common_targets", "group_score", "explanation"]
ACCOUNT_COLS = ["user_id", "coordination_group_id", "group_size", "n_partners", "coordination_score", "top_partners"]


def _empty():
    return {"pairs": pd.DataFrame(columns=PAIR_COLS), "groups": pd.DataFrame(columns=GROUP_COLS), "accounts": None}


def detect_coordination(users: pd.DataFrame, interactions: pd.DataFrame, social_graph: nx.Graph,
                        cfg: dict | None = None, seed: int = 42) -> dict[str, pd.DataFrame]:
    cfg = {**config.COORDINATION, **(cfg or {})}
    ids = pd.Index(users.user_id)
    n = len(ids)
    res = _empty()
    res["accounts"] = pd.DataFrame({"user_id": ids, "coordination_group_id": "", "group_size": 0, "n_partners": 0,
                                    "coordination_score": 0.0, "top_partners": ""})
    if len(interactions) < 10:
        return res

    cap = max(cfg["max_item_sources_floor"], int(cfg["max_item_sources_frac"] * n))
    Xt = build_incidence(interactions, "source_user_id", "target_user_id", ids, cap)      # accounts x target accounts
    Xp = build_incidence(interactions, "source_user_id", "post_id", ids, cap)              # accounts x posts

    # ---- candidate pairs from the three behavioural signals -------------------------------------------------
    pt = pairwise_overlap(Xt, cfg["min_shared_targets"])
    pt = pt[pt.jaccard >= cfg["min_target_jaccard"]]
    pp = pairwise_overlap(Xp, cfg["min_shared_posts"])
    ts = interactions.interaction_timestamp
    tmin = ((ts - ts.min()) / pd.Timedelta(minutes=1)).to_numpy()
    post_code = pd.factorize(interactions.post_id)[0]
    u_idx = ids.get_indexer(interactions.source_user_id)
    ok = u_idx >= 0
    sy = synchronized_pairs(u_idx[ok], post_code[ok], tmin[ok], n, cfg["windows_min"])
    sy = sy[sy[f"synced_w{cfg['windows_min'][-1]}"] >= cfg["min_synced_posts"]]
    cand = pd.concat([pt[["a", "b"]], pp[["a", "b"]], sy[["a", "b"]]]).drop_duplicates().reset_index(drop=True)
    if cand.empty:
        return res
    a, b = cand.a.to_numpy(), cand.b.to_numpy()

    # ---- exact evidence for every candidate -----------------------------------------------------------------
    t_int, t_jac = rowwise_overlap(Xt, a, b)
    p_int, _ = rowwise_overlap(Xp, a, b)
    A = sps.csr_matrix(nx.to_scipy_sparse_array(social_graph, nodelist=list(ids), weight=None, format="csr").astype(np.float32))
    _, n_jac = rowwise_overlap(A, a, b)
    df = cand.merge(sy, on=["a", "b"], how="left").fillna(0)
    df["target_shared"], df["target_jaccard"], df["post_shared"], df["network_jaccard"] = t_int, t_jac, p_int, n_jac
    w1, w5, w15 = cfg["window_weights"]
    ws = cfg["windows_min"]
    df["sync_weighted"] = w1 * df[f"synced_w{ws[0]}"] + w5 * df[f"synced_w{ws[1]}"] + w15 * df[f"synced_w{ws[2]}"]
    df["evidence"] = ((df.target_shared >= cfg["min_shared_targets"]) & (df.target_jaccard >= cfg["min_target_jaccard"])).astype(int) \
        + (df.post_shared >= cfg["min_shared_posts"]).astype(int) \
        + (df[f"synced_w{ws[-1]}"] >= cfg["min_synced_posts"]).astype(int)

    w = cfg["weights"]
    c_target = np.minimum(1, df.target_jaccard / cfg["jaccard_ref"])
    c_sync = np.minimum(1, df.sync_weighted / cfg["sync_saturation"])
    c_post = np.minimum(1, df.post_shared / cfg["post_saturation"])
    c_net = np.minimum(1, df.network_jaccard / cfg["network_ref"])
    df["pair_score"] = w["target"] * c_target + w["sync"] * c_sync + w["post"] * c_post + w["network"] * c_net
    keep = (df.pair_score >= cfg["edge_score_threshold"]) & (df.evidence >= cfg["min_evidence"])
    if cfg.get("require_sync", True):
        keep &= df[f"synced_w{ws[-1]}"] >= cfg["min_synced_posts"]
    df = df[keep].copy()
    if df.empty:
        return res
    df["user_a"], df["user_b"] = ids[df.a.to_numpy()], ids[df.b.to_numpy()]
    for c in ("synced_w1", "synced_w5", "synced_w15"):
        if c not in df:
            df[c] = 0
    pairs = df[PAIR_COLS].sort_values("pair_score", ascending=False).reset_index(drop=True)

    # ---- groups = Louvain communities of the coordination graph ---------------------------------------------
    CG = nx.Graph()
    CG.add_weighted_edges_from(zip(pairs.user_a, pairs.user_b, pairs.pair_score))
    parts = nx.community.louvain_communities(CG, weight="weight", seed=seed)
    parts = [p for p in parts if len(p) >= cfg["min_group_size"]]
    src_targets = interactions.groupby("source_user_id").target_user_id.agg(set)
    rows = []
    for p in parts:
        sub = CG.subgraph(p)
        m = len(p)
        density = sub.number_of_edges() / (m * (m - 1) / 2)
        sp = pairs[pairs.user_a.isin(p) & pairs.user_b.isin(p)]
        mean_score = float(sp.pair_score.mean())
        gscore = 0.7 * mean_score + 0.3 * min(1.0, density / 0.6)
        if gscore < cfg["group_score_threshold"]:
            continue
        tcount = pd.Series([t for u in p for t in src_targets.get(u, set())]).value_counts()
        common = tcount[tcount >= max(2, int(np.ceil(0.5 * m)))]
        rows.append(dict(members="|".join(sorted(p)), size=m, internal_edges=sub.number_of_edges(), density=density,
                         mean_pair_score=mean_score, mean_target_jaccard=float(sp.target_jaccard.mean()),
                         mean_synced_posts=float(sp[f"synced_w{ws[-1]}"].mean()), n_common_targets=len(common),
                         common_targets="|".join(common.index[:10]), group_score=gscore))
    groups = pd.DataFrame(rows, columns=[c for c in GROUP_COLS if c not in ("group_id", "explanation")])
    if len(groups):
        groups = groups.sort_values("group_score", ascending=False).reset_index(drop=True)
        groups.insert(0, "group_id", [f"TG-{i + 1:03d}" for i in range(len(groups))])
        groups["explanation"] = [
            f"{r.group_id}: {r['size']} accounts; average target-set overlap (Jaccard) {r.mean_target_jaccard:.0%}; "
            f"synchronised on {r.mean_synced_posts:.1f} posts per pair within {ws[-1]} min; "
            f"{r.n_common_targets} targets engaged by at least half of the members; "
            f"internal coordination density {r.density:.0%}; group score {r.group_score:.2f}."
            for _, r in groups.iterrows()]
    # ---- account-level table --------------------------------------------------------------------------------
    acc = res["accounts"].set_index("user_id")
    gscore_of = {}
    for _, r in groups.iterrows():
        for u in r.members.split("|"):
            acc.loc[u, ["coordination_group_id", "group_size"]] = [r.group_id, r["size"]]
            gscore_of[u] = r.group_score
    strength = {}
    for u, d in CG.degree():
        sc = sorted((x["weight"] for x in CG[u].values()), reverse=True)[:3]
        strength[u] = float(np.mean(sc))
        acc.loc[u, "n_partners"] = d
        acc.loc[u, "top_partners"] = "|".join(sorted(CG[u], key=lambda v: -CG[u][v]["weight"])[:3])
    s = pd.Series(strength).reindex(acc.index).fillna(0.0)
    g_ = pd.Series(gscore_of).reindex(acc.index).fillna(0.0)
    acc["coordination_score"] = np.clip(0.5 * s + 0.5 * g_, 0, 1)         # edge strength + group strength, 0 if unlinked
    acc = acc.reset_index()
    acc["group_size"] = acc.group_size.astype(int); acc["n_partners"] = acc.n_partners.astype(int)
    return {"pairs": pairs, "groups": groups, "accounts": acc[ACCOUNT_COLS]}


def evaluate_groups(groups: pd.DataFrame, truth: pd.DataFrame, users: pd.DataFrame) -> dict:
    """Compare detected groups with the planted ones - EVALUATION ONLY (ground truth is used nowhere else)."""
    planted = truth.groupby("group_id").user_id.apply(set).to_dict()
    detected = {r.group_id: set(r.members.split("|")) for r in groups.itertuples()} if len(groups) else {}
    sus = set(users.loc[users.is_synthetic_suspicious == 1, "user_id"])
    purity = [len(m & sus) / len(m) for m in detected.values()]
    planted_all = set().union(*planted.values()) if planted else set()
    found = set().union(*detected.values()) if detected else set()
    best = []
    for pid, pm in planted.items():
        j = max((len(pm & dm) / len(pm | dm) for dm in detected.values()), default=0.0)
        best.append(j)
    return dict(
        n_detected_groups=len(detected), n_planted_groups=len(planted),
        mean_group_purity=float(np.mean(purity)) if purity else 0.0,
        planted_members_found=len(planted_all & found), planted_members_total=len(planted_all),
        planted_member_recall=len(planted_all & found) / len(planted_all) if planted_all else 0.0,
        detected_members=len(found), detected_member_precision=len(found & sus) / len(found) if found else 0.0,
        mean_best_jaccard_per_planted_group=float(np.mean(best)) if best else 0.0,
        planted_groups_recovered_jaccard_ge_0_5=int(sum(j >= 0.5 for j in best)))
