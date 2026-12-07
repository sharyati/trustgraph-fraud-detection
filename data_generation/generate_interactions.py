"""Posts, interactions and planted campaigns.

Behaviour models (all noisy, none identical):
  normal       - session-based activity around a personal peak hour; targets = favourites / followees / community
  coordinated  - behaves like a normal user *plus* takes part in timed campaign bursts on shared target posts
  bot          - fixed-ish intervals (regular), 24h activity, repeats the same ~10 targets
  spam         - bursty waves, many different targets, mention/comment heavy
  fake         - short activity period after creation, repeated likes on a few popular accounts
Decoys: organic "viral" bursts by unrelated normal users (synchronised + shared target, but NOT repeated).
Times inside this module are float *minutes since the start of the observation window*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from data_generation.generate_network import CAMPAIGN_DESC, CAMPAIGN_TYPE

TYPE_P = {"organic": [0.65, 0.15, 0.10, 0.10], "bot": [0.55, 0.15, 0.25, 0.05],
          "spam": [0.20, 0.35, 0.05, 0.40], "fake": [0.80, 0.10, 0.05, 0.05]}   # like, comment, share, mention
CAMPAIGN_TYPE_P = {"engagement_ring": [0.55, 0.30, 0.15, 0.0], "bot_network": [0.60, 0.05, 0.35, 0.0],
                   "fake_account_farm": [0.90, 0.10, 0.0, 0.0], "spam_cluster": [0.15, 0.35, 0.0, 0.50]}
SPREAD_MIN = {"coordinated": 8.0, "bot": 1.5, "fake": 12.0, "spam": 5.0}         # std-dev of reaction delay (minutes)
PARTICIPATION = {"coordinated": 0.75, "bot": 0.90, "fake": 0.85, "spam": 0.70}   # chance a member joins a burst
SUS_MEDIAN = {"bot": 280, "spam": 160, "fake": 70, "coordinated": 40}
SUS_SIGMA = {"bot": 0.4, "spam": 0.4, "fake": 0.5, "coordinated": 0.5}


def generate_interactions(users, follows, groups, n_interactions, rng, obs_start, obs_end, cliques=()):
    n, W = len(users), (obs_end - obs_start).days
    ids = users.user_id.to_numpy()
    idx_of = {u: i for i, u in enumerate(ids)}
    created_d = ((users.account_created_at - obs_start).dt.total_seconds() / 86400).to_numpy()
    created_min = created_d * 1440.0
    d0 = np.clip(np.ceil(created_d).astype(int), 0, W - 3)               # first day an account can act
    atype, persona = users.account_type.to_numpy(), users["_persona"].to_numpy()
    comm, peak, psd = users["_community"].to_numpy(), users["_peak_hour"].to_numpy(), users["_peak_sd"].to_numpy()
    pop = (users.follower_count.to_numpy() + 1.0) ** 0.8
    gcum, all_idx = np.cumsum(pop), np.arange(n)
    scum = np.cumsum(pop ** 0.6)                                         # spam targets: flatter than popularity
    comm_members = {c: np.where(comm == c)[0] for c in np.unique(comm)}
    comm_cum = {c: np.cumsum(pop[v]) for c, v in comm_members.items()}

    def pick_pop(idx, cum, size):
        return idx[np.minimum(np.searchsorted(cum, rng.random(size) * cum[-1]), len(idx) - 1)]

    fs = follows.source_user_id.map(idx_of).to_numpy(); ft = follows.target_user_id.map(idx_of).to_numpy()
    o = np.argsort(fs, kind="stable"); fs, ft = fs[o], ft[o]
    f_start = np.searchsorted(fs, np.arange(n + 1))
    followees = lambda i: ft[f_start[i]:f_start[i + 1]]

    # ------------------------------------------------------------------ posts
    p_cnt = rng.poisson(users["_post_rate"].to_numpy())
    post_creator = np.repeat(all_idx, p_cnt)
    lo = np.maximum(created_d[post_creator], -30.0)
    post_t = (lo + rng.random(len(post_creator)) * (W - 0.05 - lo)) * 1440.0
    post_topic = np.where(rng.random(len(post_creator)) < 0.8, comm[post_creator] % 10,
                          rng.integers(0, 10, len(post_creator)))
    n_base_posts = len(post_creator)
    p_start = np.concatenate([[0], np.cumsum(p_cnt)])

    def posts_for(creators):
        cnt = p_cnt[creators]; ok = cnt > 0
        out = np.empty(len(creators), dtype=int)
        out[ok] = p_start[creators[ok]] + (rng.random(ok.sum()) * cnt[ok]).astype(int)
        if (~ok).any():
            out[~ok] = rng.integers(0, n_base_posts, (~ok).sum())
        return out

    # ------------------------------------------------------------------ interaction budget per account
    scale = (n_interactions / n) / 16.7
    k = np.zeros(n, dtype=int)
    for t, med in SUS_MEDIAN.items():
        m = atype == t
        k[m] = np.maximum(5, rng.lognormal(np.log(med * scale), SUS_SIGMA[t], m.sum())).astype(int)
    sus_total = int(k.sum())
    nrm = atype == "normal"
    mult = pd.Series(persona).map({"power": 4.0, "influencer": 0.5, "new": 0.7}).fillna(1.0).to_numpy()
    wts = rng.lognormal(0, 1.0, n) * mult * nrm
    budget = max(int(n_interactions * 0.4), n_interactions - sus_total - 600)
    k[nrm] = rng.multinomial(budget, wts[nrm] / wts[nrm].sum())

    S, P, T, Y, C = [], [], [], [], []                                  # event columns

    def sessions(i, kk, peak_i, sd_i, d_lo, d_hi, per_session):
        n_sess = max(1, int(round(kk / per_session)))
        day = rng.integers(d_lo, max(d_lo + 1, d_hi), n_sess)
        hour = rng.normal(peak_i, sd_i, n_sess) % 24
        start = day * 1440.0 + hour * 60.0 + rng.uniform(0, 60, n_sess)
        return start[rng.integers(0, n_sess, kk)] + rng.exponential(12, kk)

    for i in range(n):
        kk = int(k[i])
        if kk <= 0:
            continue
        t = atype[i]
        if t in ("normal", "coordinated"):
            foll = followees(i)
            pool = foll if len(foll) else comm_members[comm[i]]
            favs = rng.choice(pool, size=min(len(pool), int(rng.integers(3, 8))), replace=False)
            r = rng.random(kk); cre = np.empty(kk, dtype=int)
            m1, m2, m3 = r < 0.30, (r >= 0.30) & (r < 0.62), (r >= 0.62) & (r < 0.85)
            m4 = r >= 0.85
            cre[m1] = rng.choice(favs, m1.sum()); cre[m2] = rng.choice(pool, m2.sum())
            cre[m3] = pick_pop(comm_members[comm[i]], comm_cum[comm[i]], m3.sum())
            cre[m4] = pick_pop(all_idx, gcum, m4.sum())
            tm = sessions(i, kk, peak[i], psd[i], d0[i], W, rng.uniform(2, 5))
            ty = rng.choice(4, kk, p=TYPE_P["organic"])
        elif t == "bot":
            favs = pick_pop(all_idx, gcum, int(rng.integers(6, 16)))
            use_fav = rng.random(kk) < rng.uniform(0.55, 0.80)
            cre = np.where(use_fav, rng.choice(favs, kk), pick_pop(all_idx, gcum, kk))
            days_avail = np.arange(d0[i], W)
            days = rng.choice(days_avail, min(int(rng.integers(10, 40)), len(days_avail)), replace=False)
            per_day = int(np.ceil(kk / len(days)))
            base = rng.uniform(3, 25); jit = base * rng.choice([0.05, 0.12, 0.30])
            tm = np.concatenate([d * 1440.0 + rng.uniform(0, 1440) + np.cumsum(np.maximum(0.2, base + rng.normal(0, jit, per_day)))
                                 for d in days])[:kk]
            kk = len(tm); cre = cre[:kk]
            ty = rng.choice(4, kk, p=TYPE_P["bot"])
        elif t == "spam":
            cre = pick_pop(all_idx, scum, kk)
            n_waves = int(rng.integers(8, 20))
            ws = rng.uniform(d0[i] * 1440.0, W * 1440.0 - 120, n_waves)
            tm = ws[rng.integers(0, n_waves, kk)] + rng.exponential(8, kk)
            ty = rng.choice(4, kk, p=TYPE_P["spam"])
        else:  # fake
            favs = pick_pop(all_idx, gcum, int(rng.integers(4, 10)))
            cre = np.where(rng.random(kk) < 0.6, rng.choice(favs, kk), pick_pop(all_idx, gcum, kk))
            span = int(rng.integers(10, 60))
            tm = sessions(i, kk, rng.uniform(0, 24), 6.0, d0[i], min(W, d0[i] + span), rng.uniform(3, 8))
            ty = rng.choice(4, kk, p=TYPE_P["fake"])
        S.append(np.full(kk, i)); P.append(posts_for(cre)); T.append(tm); Y.append(ty)
        C.append(np.full(kk, "", dtype=object))

    # ------------------------------------------------------------------ planted campaigns + decoys
    x_creator, x_t, x_topic = [], [], []
    next_post = n_base_posts

    def new_posts(creators, times):
        nonlocal next_post
        x_creator.extend(creators); x_t.extend(times); x_topic.extend(rng.integers(0, 10, len(creators)).tolist())
        ids_ = list(range(next_post, next_post + len(creators)))
        next_post += len(creators)
        return np.array(ids_)

    camp_info = {}
    for g in groups:
        members, targets = np.array(g["members"]), np.array(g["targets"])
        spread, q = SPREAD_MIN[g["account_type"]], PARTICIPATION[g["account_type"]]
        c_min = created_d[members]
        lo_day = max(float(np.quantile(c_min, 0.6)) + 1.0, 1.0)
        hi_day = W - 0.5
        if hi_day - lo_day < 3:
            lo_day = max(hi_day - 3, 0.0)
        n_bursts = int(rng.integers(4, 9))
        starts = np.sort(rng.uniform(lo_day * 1440.0, hi_day * 1440.0, n_bursts))
        part_set, t_first, t_last = set(), np.inf, -np.inf
        for b0 in starts:
            tg = rng.choice(targets, int(rng.integers(2, 6)), replace=False)
            posts_b = new_posts(tg.tolist(), (b0 - rng.uniform(5, 90, len(tg))).tolist())
            active = members[(rng.random(len(members)) < q) & (created_min[members] < b0 - 60)]
            for m in active:
                chosen = posts_b[rng.random(len(posts_b)) < 0.75]
                if len(chosen) == 0:
                    chosen = posts_b[:1]
                tm = b0 + np.abs(rng.normal(0, spread, len(chosen)))
                S.append(np.full(len(chosen), m)); P.append(chosen); T.append(tm)
                Y.append(rng.choice(4, len(chosen), p=CAMPAIGN_TYPE_P[g["group_type"]]))
                C.append(np.full(len(chosen), g["campaign_id"], dtype=object))
                part_set.add(int(m)); t_first = min(t_first, b0); t_last = max(t_last, tm.max())
        camp_info[g["campaign_id"]] = dict(participants=sorted(part_set), start=t_first, end=t_last)

    # organic viral bursts (decoys): many unrelated normal users react within an hour, once
    nrm_idx = np.where(nrm & (users.account_age_days.to_numpy() >= 30))[0]
    star = np.where(persona == "influencer")[0]
    star = star if len(star) else nrm_idx
    for _ in range(int(1.5 * len(groups)) + 2):
        t0 = rng.uniform(5 * 1440.0, (W - 1) * 1440.0)
        post_v = new_posts([int(rng.choice(star))], [t0 - rng.uniform(10, 60)])
        who = rng.choice(nrm_idx, int(min(len(nrm_idx), rng.integers(25, 70))), replace=False)
        who = who[created_min[who] < t0 - 60]
        S.append(who); P.append(np.full(len(who), post_v[0])); T.append(t0 + rng.exponential(25, len(who)))
        Y.append(rng.choice(4, len(who), p=[0.8, 0.15, 0.05, 0.0])); C.append(np.full(len(who), "", dtype=object))

    # friend cliques (decoys): members post and the others react within minutes, repeatedly
    for m in cliques:
        m = np.array(m)
        for _ in range(int(rng.integers(10, 20))):
            t0 = rng.uniform(3 * 1440.0, (W - 1) * 1440.0)
            author = int(rng.choice(m))
            if created_min[author] > t0 - 120:
                continue
            pid = new_posts([author], [t0])[0]
            react = m[(m != author) & (rng.random(len(m)) < 0.6) & (created_min[m] < t0 - 60)]
            S.append(react); P.append(np.full(len(react), pid)); T.append(t0 + rng.exponential(8, len(react)))
            Y.append(rng.choice(4, len(react), p=[0.6, 0.3, 0.1, 0.0])); C.append(np.full(len(react), "", dtype=object))

    # ------------------------------------------------------------------ assemble
    src, post, tmin, ty, camp = (np.concatenate(a) for a in (S, P, T, Y, C))
    all_creator = np.concatenate([post_creator, np.array(x_creator, dtype=int)])
    all_pt = np.concatenate([post_t, np.array(x_t, dtype=float)])
    all_topic = np.concatenate([post_topic, np.array(x_topic, dtype=int)])
    cre = all_creator[post]
    keep = cre != src
    src, post, tmin, ty, camp, cre = src[keep], post[keep], tmin[keep], ty[keep], camp[keep], cre[keep]
    tmin = np.maximum(tmin, created_min[src] + 30.0)                          # never before the account exists
    # A post must exist before anyone reacts to it. Instead of clamping reactions to the post time (which would make
    # every ordinary user look synchronised), move each background post to just before its earliest reaction.
    base = post < n_base_posts
    earliest = np.full(len(all_pt), np.inf)
    np.minimum.at(earliest, post[base], tmin[base])
    moved = np.where(np.isfinite(earliest), earliest - rng.uniform(1, 30, len(all_pt)), all_pt)
    all_pt = np.where(moved < all_pt, np.maximum(moved, created_min[all_creator] + 1.0), all_pt)
    tmin = np.maximum(tmin, all_pt[post] + rng.uniform(1, 30, len(tmin)))      # still never before the post exists
    tmin = np.clip(tmin, 0.0, W * 1440.0 - 1.0)

    order = np.argsort(tmin, kind="stable")
    src, post, tmin, ty, camp, cre = src[order], post[order], tmin[order], ty[order], camp[order], cre[order]
    inter = pd.DataFrame({
        "interaction_id": [f"INT_{j + 1:07d}" for j in range(len(src))],
        "source_user_id": ids[src], "target_user_id": ids[cre],
        "post_id": [f"P_{p + 1:06d}" for p in post],
        "interaction_type": np.array(config.INTERACTION_TYPES, dtype=object)[ty],
        "interaction_timestamp": obs_start + pd.to_timedelta(tmin, unit="m"),
        "campaign_id": np.where(camp == "", None, camp),
    })
    engagement = np.bincount(post, minlength=len(all_creator))
    posts_df = pd.DataFrame({
        "post_id": [f"P_{p + 1:06d}" for p in range(len(all_creator))],
        "creator_user_id": ids[all_creator],
        "created_at": obs_start + pd.to_timedelta(all_pt, unit="m"),
        "topic": np.array(config.TOPICS, dtype=object)[all_topic % 10],
        "engagement_count": engagement,
    })
    rows = []
    gmap = {g["campaign_id"]: g for g in groups}
    for cid, info in camp_info.items():
        if not info["participants"]:
            continue
        g = gmap[cid]
        rows.append(dict(
            campaign_id=cid, campaign_type=CAMPAIGN_TYPE[g["group_type"]],
            start_time=obs_start + pd.to_timedelta(info["start"], unit="m"),
            end_time=obs_start + pd.to_timedelta(min(info["end"], W * 1440.0 - 1), unit="m"),
            campaign_description=CAMPAIGN_DESC[g["group_type"]],
            participating_accounts="|".join(ids[info["participants"]])))
    campaigns = pd.DataFrame(rows, columns=["campaign_id", "campaign_type", "start_time", "end_time",
                                            "campaign_description", "participating_accounts"])
    return inter, posts_df, campaigns
