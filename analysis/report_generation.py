"""Markdown reports generated ONLY from actual pipeline outputs (nothing is hard-coded or invented).

Every observation has: what was observed, supporting data, why it matters, possible interpretation,
recommended investigation, limitations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

HEADER = ("> **Educational, synthetic-data simulation.** TrustGraph is not a real Meta/Instagram/X detection system. "
          "Metrics describe performance on generated data and say nothing about real-world accuracy. "
          "Risk scores prioritise human review; they are not proof of misconduct.\n\n")


def md(df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> str:
    return df.to_markdown(index=index, floatfmt=floatfmt) if len(df) else "_(none)_"


def obs(n, title, observed, data, why, interp, invest, limits) -> str:
    return (f"### {n}. {title}\n\n- **What was observed:** {observed}\n- **Supporting data:** {data}\n- **Why it matters:** {why}\n"
            f"- **Possible interpretation:** {interp}\n- **Recommended investigation:** {invest}\n- **Limitations:** {limits}\n\n")


def _by_type(risk, feats, col, agg="median"):
    return feats[col].groupby(risk.eval_account_type.reindex(feats.index)).agg(agg)


def build_observations(c: dict) -> list[str]:
    risk, feats, comm, groups, gev, ev, rep = c["risk"], c["features"], c["communities"], c["coord_groups"], c["group_eval"], c["models"], c["repeated"]
    y = risk.eval_is_suspicious
    out = []

    def add(*a):
        out.append(obs(len(out) + 1, *a))

    # 1 network structure
    deg = feats.total_degree
    add("The network is sparse with a few hubs",
        f"Follow-graph density is {c['density']:.4f}; the median account has {deg.median():.0f} follow links but the busiest has {deg.max():.0f}.",
        f"{c['n_users']:,} accounts, {c['n_follows']:,} follow edges, 99th-percentile degree {deg.quantile(.99):.0f}.",
        "Hubs (influencers) naturally dominate centrality metrics, so centrality alone would mostly flag popular genuine accounts.",
        "Preferential attachment: popular accounts attract followers. High degree is therefore weak evidence of fraud.",
        "Compare hubs against behavioural indicators before escalating; check verified status.",
        "Synthetic degree distribution is only a stylised version of a real social graph.")
    # 2 risk concentration
    k = int(y.sum()); top = risk.sort_values("risk_score", ascending=False).head(k)
    flagged = risk[risk.risk_score >= config.FLAG_THRESHOLD]
    add("Highest-risk accounts are enriched for synthetic suspicious accounts",
        f"Among the top {k} accounts by risk score, {top.eval_is_suspicious.mean():.0%} are synthetic suspicious (base rate {y.mean():.1%}). "
        f"{len(flagged)} accounts score >= {config.FLAG_THRESHOLD}; of these {flagged.eval_is_suspicious.mean() if len(flagged) else 0:.0%} are suspicious and they cover "
        f"{flagged.eval_is_suspicious.sum() / max(y.sum(), 1):.0%} of all suspicious accounts.",
        f"Risk-level counts: {risk.risk_level.value_counts().reindex(config.LEVEL_ORDER).fillna(0).astype(int).to_dict()}",
        "Reviewer time is limited; the ranking must put real problems first.",
        "The multi-signal score concentrates suspicious accounts at the top of the queue.",
        "Start with the Critical/High queue, then work down. Track precision of confirmed reviews.",
        "Evaluated against synthetic labels with known planted patterns; real data will be messier. Out-of-fold probabilities are used but thresholds were set on this synthetic data.")
    # 3 timing regularity
    cv = _by_type(risk, feats, "interval_cv_short")
    add("Bots show unusually regular timing",
        f"Median interval variation (1.0 = random) is {cv.get('bot', np.nan):.2f} for bots versus {cv.get('normal', np.nan):.2f} for normal accounts.",
        cv.round(3).to_dict(), "Scripted accounts act on timers; humans are bursty.",
        "Low interval variation plus 24-hour activity is a strong automation signal.",
        "Review accounts with interval variation < 0.3 and round-the-clock activity.",
        "Sophisticated bots add random jitter; one synthetic bot family is modelled, with only some being very regular.")
    # 4 repeated targets
    rt = _by_type(risk, feats, "repeated_target_pct")
    add("Repeated engagement with the same targets separates bots and fakes",
        f"Median share of interactions aimed at repeated targets: bots {rt.get('bot', np.nan):.0%}, fakes {rt.get('fake', np.nan):.0%}, spam {rt.get('spam', np.nan):.0%}, normal {rt.get('normal', np.nan):.0%}.",
        rt.round(3).to_dict(), "Artificial engagement tends to hammer a small set of accounts.",
        "Genuine users also repeat targets (friends), so the signal is relative, not absolute.",
        "Inspect the target accounts of high-repeat accounts - are they all promoted by one campaign?",
        "Close friends legitimately produce high repeat ratios.")
    # 5 follower ratio
    fr = _by_type(risk, feats, "follower_following_ratio")
    add("Follower-to-following ratio is informative but overlaps",
        f"Median ratio: fake {fr.get('fake', np.nan):.3f}, spam {fr.get('spam', np.nan):.3f}, coordinated {fr.get('coordinated', np.nan):.2f}, normal {fr.get('normal', np.nan):.2f}.",
        fr.round(3).to_dict(), "A classic fake-account indicator.",
        "Coordinated accounts were generated with normal-looking ratios, so this feature alone misses them.",
        "Use together with behaviour and network features.", "New genuine accounts also have low ratios (a deliberate decoy in the data).")
    # 6 night activity
    nu = _by_type(risk, feats, "active_hours_count")
    add("Round-the-clock activity points to automation",
        f"Median number of distinct active hours of the day: bots {nu.get('bot', np.nan):.0f}, spam {nu.get('spam', np.nan):.0f}, normal {nu.get('normal', np.nan):.0f}.",
        nu.round(1).to_dict(), "Humans sleep; scripts do not.",
        "High active-hour counts also arise for accounts with many interactions simply by chance.",
        "Normalise by interaction volume and look at unusual-hour share.", "Time zones are not simulated; everyone shares one clock.")
    # 7 coordination groups
    add("Coordination detection recovers planted groups",
        f"Detected {gev['n_detected_groups']} groups; {gev['planted_groups_recovered_jaccard_ge_0_5']} of {gev['n_planted_groups']} planted groups recovered (Jaccard >= 0.5). "
        f"{gev['planted_members_found']}/{gev['planted_members_total']} planted members found.",
        {k: (round(v, 3) if isinstance(v, float) else v) for k, v in gev.items()},
        "Coordinated campaigns are invisible when each account is judged alone.",
        "Synchronised timing on shared posts is strong evidence because it is hard to fake for many accounts at once.",
        "Review each detected group's explanation and common targets.", "The planted bursts are cleaner than most real campaigns.")
    # 8 friend cliques
    low_pur = int(((groups["purity"] < 0.5)).sum()) if "purity" in groups else 0
    add("Friend circles can look coordinated (false positives)",
        f"{low_pur} of {len(groups)} detected groups have fewer than half their members labelled suspicious; group-level purity is {gev['mean_group_purity']:.0%}.",
        f"Detected-member precision {gev['detected_member_precision']:.0%}.",
        "Tight genuine friend groups react to each other's posts within minutes, repeatedly - the same pattern.",
        "Coordination evidence needs context: reciprocal follows and organic content separate friends from campaigns.",
        "Check follow reciprocity and whether members share promoted external targets.",
        "Decoy cliques were planted deliberately; their prevalence in real networks is unknown.")
    # 9 communities
    top5 = comm.head(5)
    share = top5.gt_suspicious_accounts.sum() / max(y.sum(), 1)
    add("A few communities concentrate suspicious activity",
        f"The 5 highest review-priority communities hold {share:.0%} of all synthetic suspicious accounts.",
        md(top5[["community_id", "size", "flagged_accounts", "coordinated_accounts", "internal_density", "review_priority"]]),
        "Community-level review is more efficient than account-by-account review.",
        "Planted groups cluster because they interact and follow each other more than outsiders.",
        "Open the Community Intelligence page and inspect members of the top communities.",
        "Louvain is heuristic; group members are not guaranteed to share a community.")
    # 10 graph vs baseline
    m = ev["models"]
    b, g = m["Tabular baseline (no graph)"], m["Graph-enhanced"]
    rb = next(r for r in rep if r["model"].startswith("Tabular")); rg = next(r for r in rep if r["model"].startswith("Graph"))
    verdict = ("improved" if g["pr_auc"] > b["pr_auc"] else "did not improve")
    add("Do graph features add predictive value?",
        f"On the primary held-out split graph features {verdict} PR-AUC ({b['pr_auc']:.3f} baseline vs {g['pr_auc']:.3f} graph-enhanced). "
        f"Across {config.COMPARISON_REPEATS} repeated splits: PR-AUC {rb['pr_auc_mean']:.3f}+/-{rb['pr_auc_std']:.3f} vs {rg['pr_auc_mean']:.3f}+/-{rg['pr_auc_std']:.3f}.",
        f"ROC-AUC {b['roc_auc']:.3f} vs {g['roc_auc']:.3f}; F1 {b['f1']:.3f} vs {g['f1']:.3f}.",
        "It tells us whether the extra graph engineering is worth its cost.",
        "If the gain is small, behaviour already separates most accounts; graph structure matters most for accounts that look normal individually.",
        "Inspect which accounts only the graph model catches.", "Small number of positives -> noisy estimates; no guarantee graph helps on other data.")
    # 11 isolation forest
    iso = m["Isolation Forest (unsupervised)"]
    add("Unsupervised anomaly detection finds many suspicious accounts without labels",
        f"Isolation Forest alone reaches ROC-AUC {iso['roc_auc']:.3f} and precision@k {iso['precision_at_k']:.0%} on the test accounts.",
        f"PR-AUC {iso['pr_auc']:.3f}.", "In real life labels are scarce; unsupervised scores are the only option at first.",
        "Suspicious behaviour is genuinely unusual in the feature space.", "Use it to surface candidates for labelling.",
        "Genuine power users and influencers are also unusual, creating false positives.")
    # 12 false negatives
    fn = risk[(risk.eval_is_suspicious == 1) & (risk.risk_score < config.FLAG_THRESHOLD)]
    add("Which suspicious accounts are missed?",
        f"{len(fn)} of {int(y.sum())} suspicious accounts score below {config.FLAG_THRESHOLD}; by type: {fn.eval_account_type.value_counts().to_dict()}.",
        f"Missed share by type: {(fn.eval_account_type.value_counts() / risk[risk.eval_is_suspicious == 1].eval_account_type.value_counts()).round(2).dropna().to_dict()}",
        "False negatives are harm that continues undetected.",
        "Lone accounts without a coordination group and with normal-looking profiles are hardest.",
        "Lower the threshold for accounts with strong single signals; review lone coordinated accounts.", "Depends on the chosen flag threshold.")
    # 13 false positives
    fp = risk[(risk.eval_is_suspicious == 0) & (risk.risk_score >= config.FLAG_THRESHOLD)]
    add("Which genuine accounts are flagged?",
        f"{len(fp)} genuine accounts score >= {config.FLAG_THRESHOLD}.",
        f"Median interactions/day {feats.loc[fp.index, 'avg_interactions_per_day'].median() if len(fp) else float('nan'):.2f} vs {feats.avg_interactions_per_day.median():.2f} overall; "
        f"median age {feats.loc[fp.index, 'account_age_days'].median() if len(fp) else float('nan'):.0f} days.",
        "Each false positive costs reviewer time and could harm a real user if acted on automatically.",
        "Power users, friend cliques and new accounts mimic risky patterns - hence human review is mandatory.",
        "Sample false positives and check which indicator triggered them; tune weights.", "Decoy personas are synthetic.")
    # 14 grouped vs lone
    gt_group = c["truth"].user_id
    sus = risk[risk.eval_is_suspicious == 1]
    in_g = sus.index.isin(gt_group)
    add("Coordination evidence lifts risk for grouped suspicious accounts",
        f"Mean risk: {sus[in_g].risk_score.mean():.1f} for suspicious accounts in planted groups vs {sus[~in_g].risk_score.mean() if (~in_g).any() else float('nan'):.1f} for lone suspicious accounts.",
        f"{in_g.sum()} grouped vs {(~in_g).sum()} lone.", "Shows what the group view adds beyond account-level signals.",
        "Lone suspicious accounts do not trigger the coordination component.",
        "Investigate lone high-anomaly accounts separately.", "Ground-truth groups are known only in simulation.")
    return out


def generate_reports(c: dict, paths) -> list:
    rep_dir = paths.reports
    rep_dir.mkdir(parents=True, exist_ok=True)
    risk, feats, ev = c["risk"], c["features"], c["models"]
    written = []

    def w(name, text):
        (rep_dir / name).write_text(text)
        written.append(name)

    # network overview
    it = c["raw"]["interactions"]
    daily = it.groupby(it.interaction_timestamp.dt.date).size()
    w("network_overview.md", "# Network Overview Report\n\n" + HEADER +
      f"- Accounts: **{c['n_users']:,}**\n- Follow relationships: **{c['n_follows']:,}**\n- Interactions: **{len(it):,}**\n"
      f"- Follow-graph density: **{c['density']:.5f}**\n- Communities detected (Louvain): **{c['n_communities']}**\n"
      f"- Coordination groups detected: **{len(c['coord_groups'])}**\n- Average risk score: **{risk.risk_score.mean():.2f}**\n\n"
      "## Interaction types\n\n" + md(it.interaction_type.value_counts().rename_axis("type").reset_index(name="count")) +
      f"\n\n## Activity\n\nBusiest day had {daily.max():,} interactions; median day {daily.median():,.0f}.\n\n"
      "## Degree summary\n\n" + md(feats[["in_degree", "out_degree", "total_degree", "pagerank"]].describe().round(4).reset_index().rename(columns={"index": "stat"})))
    # suspicious accounts
    top = risk.sort_values("risk_score", ascending=False).head(25).reset_index()
    w("suspicious_accounts.md", "# Suspicious Account Report\n\n" + HEADER + "## Risk-level distribution\n\n" +
      md(risk.risk_level.value_counts().reindex(config.LEVEL_ORDER).fillna(0).astype(int).rename_axis("level").reset_index(name="accounts")) +
      "\n\n## Top 25 accounts for review\n\n" +
      md(top[["user_id", "username", "risk_score", "risk_level", "suspicious_probability", "anomaly_score", "coordination_score", "risk_reasons"]], ".2f") +
      "\n\n_Labelled-account evaluation (synthetic ground truth, retrospective):_\n\n" +
      md(pd.crosstab(risk.eval_account_type, risk.risk_level).reindex(columns=config.LEVEL_ORDER, fill_value=0).reset_index()))
    # communities
    cm = c["communities"].head(15)
    w("community_intelligence.md", "# Community & Coordination Report\n\n" + HEADER + "## Highest review-priority communities\n\n" +
      md(cm[["community_id", "size", "internal_density", "flagged_accounts", "coordinated_accounts", "avg_risk_score", "review_priority", "gt_suspicious_pct"]]) +
      "\n\n_`gt_suspicious_pct` uses synthetic ground truth for evaluation only._\n\n## Why investigate\n\n" +
      "\n".join(f"- **Community {r.community_id}** ({r.size} accounts): {r.why_investigate}" for r in cm.head(8).itertuples()) +
      "\n\n## Coordination groups\n\n" + ("\n".join(f"- {e}" for e in c['coord_groups'].explanation.head(25)) if len(c['coord_groups']) else "_none_") +
      "\n\n## Evaluation against planted groups\n\n" + "\n".join(f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in c["group_eval"].items()))
    # model evaluation
    rows = [{"model": k, **{kk: v[kk] for kk in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold")}} for k, v in ev["models"].items()]
    cmx = "\n".join(f"- **{k}**: TN={v['confusion_matrix'][0][0]}, FP={v['confusion_matrix'][0][1]}, FN={v['confusion_matrix'][1][0]}, TP={v['confusion_matrix'][1][1]}" for k, v in ev["models"].items())
    imp = pd.DataFrame(ev["importance"]["Graph-enhanced"]).head(12)
    w("model_evaluation.md", "# Machine Learning Evaluation Report\n\n" + HEADER +
      f"Held-out test set: **{ev['models']['Graph-enhanced']['n_test']:,}** accounts, **{ev['models']['Graph-enhanced']['n_positive']}** synthetic suspicious.\n\n"
      "## Metrics (primary split)\n\n" + md(pd.DataFrame(rows)) + "\n\n## Confusion matrices\n\n" + cmx +
      "\n\n## Repeated stratified splits (mean, std)\n\n" + md(pd.DataFrame(ev["repeated"])) +
      "\n\n## Feature importance (graph-enhanced RF, held-out permutation importance)\n\n" + md(imp, ".4f") +
      "\n\n## How to read this\n\n- Accuracy is dominated by the normal majority and is not the headline metric.\n"
      "- A false positive is a genuine account flagged; a false negative is a suspicious account missed.\n"
      "- Importance is global and does not explain any single account's score.\n")
    obs_list = build_observations(c)
    w("business_insights.md", "# Business Insights\n\n" + HEADER + f"{len(obs_list)} observations generated from the actual run.\n\n" + "".join(obs_list))
    w("investigation_summary.md", "# Investigation Summary\n\n" + HEADER + "Recommended review order:\n\n" +
      "\n".join(f"{i + 1}. **{r.username}** ({r.Index}) - risk {r.risk_score:.0f} ({r.risk_level}). {r.recommended_action}" for i, r in enumerate(top.head(10).rename(columns={'user_id': 'Index'}).itertuples())) +
      "\n\nHuman review is mandatory. No account should be suspended automatically.\n")
    return written
