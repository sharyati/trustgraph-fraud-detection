# Business Insights

> **Educational, synthetic-data simulation.** TrustGraph is not a real Meta/Instagram/X detection system. Metrics describe performance on generated data and say nothing about real-world accuracy. Risk scores prioritise human review; they are not proof of misconduct.

14 observations generated from the actual run.

### 1. The network is sparse with a few hubs

- **What was observed:** Follow-graph density is 0.0056; the median account has 8 follow links but the busiest has 184.
- **Supporting data:** 1,000 accounts, 5,549 follow edges, 99th-percentile degree 84.
- **Why it matters:** Hubs (influencers) naturally dominate centrality metrics, so centrality alone would mostly flag popular genuine accounts.
- **Possible interpretation:** Preferential attachment: popular accounts attract followers. High degree is therefore weak evidence of fraud.
- **Recommended investigation:** Compare hubs against behavioural indicators before escalating; check verified status.
- **Limitations:** Synthetic degree distribution is only a stylised version of a real social graph.

### 2. Highest-risk accounts are enriched for synthetic suspicious accounts

- **What was observed:** Among the top 60 accounts by risk score, 92% are synthetic suspicious (base rate 6.0%). 47 accounts score >= 50; of these 100% are suspicious and they cover 78% of all suspicious accounts.
- **Supporting data:** Risk-level counts: {'Low': 929, 'Moderate': 24, 'Elevated': 16, 'High': 30, 'Critical': 1}
- **Why it matters:** Reviewer time is limited; the ranking must put real problems first.
- **Possible interpretation:** The multi-signal score concentrates suspicious accounts at the top of the queue.
- **Recommended investigation:** Start with the Critical/High queue, then work down. Track precision of confirmed reviews.
- **Limitations:** Evaluated against synthetic labels with known planted patterns; real data will be messier. Out-of-fold probabilities are used but thresholds were set on this synthetic data.

### 3. Bots show unusually regular timing

- **What was observed:** Median interval variation (1.0 = random) is 0.14 for bots versus 1.00 for normal accounts.
- **Supporting data:** {'bot': 0.141, 'coordinated': 1.004, 'fake': 1.086, 'normal': 1.0, 'spam': 1.114}
- **Why it matters:** Scripted accounts act on timers; humans are bursty.
- **Possible interpretation:** Low interval variation plus 24-hour activity is a strong automation signal.
- **Recommended investigation:** Review accounts with interval variation < 0.3 and round-the-clock activity.
- **Limitations:** Sophisticated bots add random jitter; one synthetic bot family is modelled, with only some being very regular.

### 4. Repeated engagement with the same targets separates bots and fakes

- **What was observed:** Median share of interactions aimed at repeated targets: bots 76%, fakes 62%, spam 22%, normal 0%.
- **Supporting data:** {'bot': 0.758, 'coordinated': 0.582, 'fake': 0.619, 'normal': 0.0, 'spam': 0.222}
- **Why it matters:** Artificial engagement tends to hammer a small set of accounts.
- **Possible interpretation:** Genuine users also repeat targets (friends), so the signal is relative, not absolute.
- **Recommended investigation:** Inspect the target accounts of high-repeat accounts - are they all promoted by one campaign?
- **Limitations:** Close friends legitimately produce high repeat ratios.

### 5. Follower-to-following ratio is informative but overlaps

- **What was observed:** Median ratio: fake 0.021, spam 0.012, coordinated 0.56, normal 0.67.
- **Supporting data:** {'bot': 0.117, 'coordinated': 0.558, 'fake': 0.021, 'normal': 0.672, 'spam': 0.012}
- **Why it matters:** A classic fake-account indicator.
- **Possible interpretation:** Coordinated accounts were generated with normal-looking ratios, so this feature alone misses them.
- **Recommended investigation:** Use together with behaviour and network features.
- **Limitations:** New genuine accounts also have low ratios (a deliberate decoy in the data).

### 6. Round-the-clock activity points to automation

- **What was observed:** Median number of distinct active hours of the day: bots 23, spam 14, normal 2.
- **Supporting data:** {'bot': 23.0, 'coordinated': 10.0, 'fake': 11.0, 'normal': 2.0, 'spam': 14.0}
- **Why it matters:** Humans sleep; scripts do not.
- **Possible interpretation:** High active-hour counts also arise for accounts with many interactions simply by chance.
- **Recommended investigation:** Normalise by interaction volume and look at unusual-hour share.
- **Limitations:** Time zones are not simulated; everyone shares one clock.

### 7. Coordination detection recovers planted groups

- **What was observed:** Detected 10 groups; 6 of 6 planted groups recovered (Jaccard >= 0.5). 45/47 planted members found.
- **Supporting data:** {'n_detected_groups': 10, 'n_planted_groups': 6, 'mean_group_purity': 0.6, 'planted_members_found': 45, 'planted_members_total': 47, 'planted_member_recall': 0.957, 'detected_members': 68, 'detected_member_precision': 0.662, 'mean_best_jaccard_per_planted_group': 0.954, 'planted_groups_recovered_jaccard_ge_0_5': 6}
- **Why it matters:** Coordinated campaigns are invisible when each account is judged alone.
- **Possible interpretation:** Synchronised timing on shared posts is strong evidence because it is hard to fake for many accounts at once.
- **Recommended investigation:** Review each detected group's explanation and common targets.
- **Limitations:** The planted bursts are cleaner than most real campaigns.

### 8. Friend circles can look coordinated (false positives)

- **What was observed:** 4 of 10 detected groups have fewer than half their members labelled suspicious; group-level purity is 60%.
- **Supporting data:** Detected-member precision 66%.
- **Why it matters:** Tight genuine friend groups react to each other's posts within minutes, repeatedly - the same pattern.
- **Possible interpretation:** Coordination evidence needs context: reciprocal follows and organic content separate friends from campaigns.
- **Recommended investigation:** Check follow reciprocity and whether members share promoted external targets.
- **Limitations:** Decoy cliques were planted deliberately; their prevalence in real networks is unknown.

### 9. A few communities concentrate suspicious activity

- **What was observed:** The 5 highest review-priority communities hold 65% of all synthetic suspicious accounts.
- **Supporting data:** |   community_id |    size |   flagged_accounts |   coordinated_accounts |   internal_density |   review_priority |
|---------------:|--------:|-------------------:|-----------------------:|-------------------:|------------------:|
|          8.000 |  45.000 |             12.000 |                 13.000 |              0.183 |             0.784 |
|          7.000 |  49.000 |              7.000 |                 15.000 |              0.168 |             0.584 |
|          5.000 |  50.000 |              9.000 |                  8.000 |              0.150 |             0.466 |
|          6.000 |  49.000 |              6.000 |                  6.000 |              0.139 |             0.285 |
|          2.000 | 157.000 |              0.000 |                  6.000 |              0.048 |             0.065 |
- **Why it matters:** Community-level review is more efficient than account-by-account review.
- **Possible interpretation:** Planted groups cluster because they interact and follow each other more than outsiders.
- **Recommended investigation:** Open the Community Intelligence page and inspect members of the top communities.
- **Limitations:** Louvain is heuristic; group members are not guaranteed to share a community.

### 10. Do graph features add predictive value?

- **What was observed:** On the primary held-out split graph features did not improve PR-AUC (0.944 baseline vs 0.932 graph-enhanced). Across 5 repeated splits: PR-AUC 0.952+/-0.037 vs 0.970+/-0.017.
- **Supporting data:** ROC-AUC 0.995 vs 0.993; F1 0.857 vs 0.828.
- **Why it matters:** It tells us whether the extra graph engineering is worth its cost.
- **Possible interpretation:** If the gain is small, behaviour already separates most accounts; graph structure matters most for accounts that look normal individually.
- **Recommended investigation:** Inspect which accounts only the graph model catches.
- **Limitations:** Small number of positives -> noisy estimates; no guarantee graph helps on other data.

### 11. Unsupervised anomaly detection finds many suspicious accounts without labels

- **What was observed:** Isolation Forest alone reaches ROC-AUC 0.876 and precision@k 47% on the test accounts.
- **Supporting data:** PR-AUC 0.404.
- **Why it matters:** In real life labels are scarce; unsupervised scores are the only option at first.
- **Possible interpretation:** Suspicious behaviour is genuinely unusual in the feature space.
- **Recommended investigation:** Use it to surface candidates for labelling.
- **Limitations:** Genuine power users and influencers are also unusual, creating false positives.

### 12. Which suspicious accounts are missed?

- **What was observed:** 13 of 60 suspicious accounts score below 50; by type: {'coordinated': 6, 'fake': 3, 'spam': 2, 'bot': 2}.
- **Supporting data:** Missed share by type: {'bot': 0.15, 'coordinated': 0.3, 'fake': 0.2, 'spam': 0.17}
- **Why it matters:** False negatives are harm that continues undetected.
- **Possible interpretation:** Lone accounts without a coordination group and with normal-looking profiles are hardest.
- **Recommended investigation:** Lower the threshold for accounts with strong single signals; review lone coordinated accounts.
- **Limitations:** Depends on the chosen flag threshold.

### 13. Which genuine accounts are flagged?

- **What was observed:** 0 genuine accounts score >= 50.
- **Supporting data:** Median interactions/day nan vs 0.04 overall; median age nan days.
- **Why it matters:** Each false positive costs reviewer time and could harm a real user if acted on automatically.
- **Possible interpretation:** Power users, friend cliques and new accounts mimic risky patterns - hence human review is mandatory.
- **Recommended investigation:** Sample false positives and check which indicator triggered them; tune weights.
- **Limitations:** Decoy personas are synthetic.

### 14. Coordination evidence lifts risk for grouped suspicious accounts

- **What was observed:** Mean risk: 72.4 for suspicious accounts in planted groups vs 35.3 for lone suspicious accounts.
- **Supporting data:** 47 grouped vs 13 lone.
- **Why it matters:** Shows what the group view adds beyond account-level signals.
- **Possible interpretation:** Lone suspicious accounts do not trigger the coordination component.
- **Recommended investigation:** Investigate lone high-anomaly accounts separately.
- **Limitations:** Ground-truth groups are known only in simulation.

