"""Synthetic account table for the fictional platform *SocialSphere*.

Design goals
------------
* Five account populations (normal, fake, bot, spam, coordinated) with DIFFERENT but OVERLAPPING distributions.
* Decoys: some genuine accounts look odd (brand-new users, influencers, power users) and some
  suspicious accounts look polished, so no single column separates the classes.
* Everything is driven by a seeded NumPy generator -> fully reproducible. No real personal data.

Columns starting with "_" are generator-internal (community, chronotype ...) and are dropped before saving.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ADJECTIVES = ["quiet", "bright", "rapid", "lunar", "amber", "cosmic", "gentle", "urban", "wild", "silver", "bold",
              "crisp", "dusty", "eager", "fuzzy", "golden", "hazy", "icy", "jolly", "keen", "lucky", "mellow",
              "noble", "odd", "proud", "rusty", "sunny", "tidy", "vivid", "witty"]
NOUNS = ["fox", "river", "pixel", "maple", "comet", "harbor", "falcon", "ember", "orchid", "summit", "lantern",
         "meadow", "otter", "prism", "quartz", "raven", "spruce", "tulip", "willow", "zephyr", "badger", "cedar",
         "delta", "echo", "fjord", "glacier", "heron", "island", "jungle", "kite"]

# share of each suspicious type inside the suspicious population
TYPE_SHARES = {"fake": 0.25, "bot": 0.22, "spam": 0.20, "coordinated": 0.33}


def _lognorm(rng, median, sigma, n):
    return rng.lognormal(np.log(median), sigma, n)


def _make_usernames(n, rng):
    adj, noun, num = rng.choice(ADJECTIVES, n), rng.choice(NOUNS, n), rng.integers(10, 9999, n)
    seen, out = {}, []
    for a, b, c in zip(adj, noun, num):
        name = f"{a}_{b}{c}"
        k = seen.get(name, 0)
        seen[name] = k + 1
        out.append(name if k == 0 else f"{name}_{k}")
    return out


def generate_users(n_users: int, n_suspicious: int, rng: np.random.Generator, obs_end: pd.Timestamp) -> pd.DataFrame:
    n_susp = int(min(n_suspicious, n_users // 4))
    account_type = np.full(n_users, "normal", dtype=object)
    counts = {t: int(round(n_susp * s)) for t, s in TYPE_SHARES.items()}
    counts["coordinated"] += n_susp - sum(counts.values())
    order, pos = rng.permutation(n_users), 0
    for t, c in counts.items():
        account_type[order[pos:pos + c]] = t
        pos += c

    # personas among normal users create realistic "hard negatives"
    persona = account_type.copy()
    nrm = np.where(account_type == "normal")[0]
    roll = rng.random(len(nrm))
    persona[nrm] = np.select([roll < 0.08, roll < 0.10, roll < 0.15], ["new", "influencer", "power"], default="regular")

    age = np.zeros(n_users); fol = np.zeros(n_users); fing = np.zeros(n_users)
    comp = np.zeros(n_users); rate = np.zeros(n_users)   # rate = posts created inside the 90-day window

    def ix(p):
        return np.where(persona == p)[0]

    i = ix("regular"); m = len(i)
    age[i] = rng.uniform(40, 2500, m); fol[i] = _lognorm(rng, 120, 1.1, m); fing[i] = _lognorm(rng, 180, 0.8, m)
    comp[i] = rng.beta(5, 2, m); rate[i] = _lognorm(rng, 5, 0.9, m)
    i = ix("new"); m = len(i)
    age[i] = rng.uniform(3, 60, m); fol[i] = _lognorm(rng, 15, 0.9, m); fing[i] = _lognorm(rng, 80, 0.6, m)
    comp[i] = rng.beta(3, 3, m); rate[i] = _lognorm(rng, 4, 0.8, m)
    i = ix("influencer"); m = len(i)
    age[i] = rng.uniform(300, 2500, m); fol[i] = _lognorm(rng, 15000, 0.8, m); fing[i] = _lognorm(rng, 300, 0.6, m)
    comp[i] = rng.beta(8, 1.5, m); rate[i] = _lognorm(rng, 30, 0.5, m)
    i = ix("power"); m = len(i)
    age[i] = rng.uniform(100, 2500, m); fol[i] = _lognorm(rng, 400, 1.0, m); fing[i] = _lognorm(rng, 500, 0.7, m)
    comp[i] = rng.beta(6, 2, m); rate[i] = _lognorm(rng, 15, 0.6, m)
    i = ix("fake"); m = len(i)
    age[i] = np.where(rng.random(m) < 0.55, rng.uniform(5, 150, m), rng.uniform(150, 900, m))
    fol[i] = _lognorm(rng, 25, 1.0, m); fing[i] = _lognorm(rng, 900, 0.5, m)
    comp[i] = np.where(rng.random(m) < 0.2, rng.beta(5, 2, m), rng.beta(2, 3.5, m)); rate[i] = _lognorm(rng, 3, 0.8, m)
    i = ix("bot"); m = len(i)
    age[i] = rng.uniform(20, 700, m); fol[i] = _lognorm(rng, 60, 1.0, m); fing[i] = _lognorm(rng, 500, 0.6, m)
    comp[i] = rng.beta(2.5, 3, m); rate[i] = _lognorm(rng, 15, 0.6, m)
    i = ix("spam"); m = len(i)
    age[i] = rng.uniform(10, 500, m); fol[i] = _lognorm(rng, 40, 1.0, m); fing[i] = _lognorm(rng, 1500, 0.5, m)
    comp[i] = rng.beta(2.5, 3.5, m); rate[i] = _lognorm(rng, 60, 0.5, m)
    i = ix("coordinated"); m = len(i)
    age[i] = rng.uniform(50, 1200, m); fol[i] = _lognorm(rng, 150, 0.9, m); fing[i] = _lognorm(rng, 250, 0.6, m)
    comp[i] = rng.beta(4, 2.5, m); rate[i] = _lognorm(rng, 5, 0.8, m)

    verified_p = pd.Series(persona).map({"regular": 0.015, "power": 0.02, "influencer": 0.25, "new": 0.0}).fillna(0.004).to_numpy()
    verified = (rng.random(n_users) < verified_p).astype(int)

    n_comm = max(6, n_users // 150)
    community = rng.choice(n_comm, n_users, p=rng.dirichlet(np.full(n_comm, 4.0)))

    created = obs_end - pd.to_timedelta(age + rng.random(n_users), unit="D")
    users = pd.DataFrame({
        "user_id": [f"SS_{k + 1:05d}" for k in range(n_users)],
        "username": _make_usernames(n_users, rng),
        "account_created_at": created,
        "account_age_days": (obs_end - created).days.astype(int),
        "follower_count": np.clip(fol, 0, 5e6).astype(int),
        "following_count": np.clip(fing, 1, 7500).astype(int),
        "profile_completeness": np.round(np.clip(comp, 0, 1), 3),
        "verified_status": verified,
        "account_type": account_type,
        "bio_length": np.clip(np.round(comp * rng.uniform(40, 160, n_users)), 0, 150).astype(int),
        # generator-internal helpers
        "_persona": persona, "_community": community, "_post_rate": rate,
        "_peak_hour": rng.uniform(9, 22, n_users), "_peak_sd": rng.uniform(2.5, 5.0, n_users),
    })
    return users
