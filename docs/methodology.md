# Methodology

## 1. Synthetic data (SocialSphere)
Five populations - normal, fake, bot, spam, coordinated - drawn from overlapping distributions, 90-day window, fixed seed.
**Decoys** make the task non-trivial: brand-new genuine users, influencers, power users, polished fake profiles, and *friend cliques* (tight genuine groups that react to
each other's posts within minutes). Planted **campaigns** are timed bursts: group members engage newly published target posts within minutes.
About 20% of each suspicious type are "lone" accounts outside any group. Posts are timed to precede the earliest reaction (so ordinary users are not artificially synchronised).

## 2. Graphs
| Graph | Type | Purpose |
|---|---|---|
| Follow | DiGraph | degree, PageRank, reciprocity |
| Interaction | weighted DiGraph | interaction counts, repeated targeting |
| Social | Graph (undirected) | edge weight = follow flag + log(1 + interactions); Louvain, centrality, neighbourhood features |
| Coordination | Graph | edges only where several behavioural signals agree |

## 3. Features (see `data_dictionary.md`)
Behaviour (profile + activity), temporal (intervals, bursts, night share), graph (structure, overlap, community). Leakage-prone fields are excluded; `suspicious_neighbour_ratio`
uses the **unsupervised** Isolation Forest flag, never labels. Zero denominators return 0; accounts with no interactions get neutral temporal defaults.

## 4. Communities
Louvain (NetworkX) on the social graph, seed fixed, resolution configurable. Communities are reported with size, density, internal vs external interactions, model-based
flag share and coordination share. **Review priority** measures *enrichment* of model-flagged and coordinated accounts relative to the platform-wide rate (saturating at 5x), plus average risk; density alone never raises it. A community is marked for review when priority >= 0.40 and it has >= 3 flagged accounts.

## 5. Coordination engine
For each candidate pair of accounts:

| Signal | Definition |
|---|---|
| Shared targets | Jaccard J(A,B) = abs(A and B) / abs(A or B) over interaction-target sets (targets engaged by > 3% of accounts are excluded as uninformative) |
| Synchronisation | number of distinct posts both engaged within 1 / 5 / 15 minutes; weighted 0.2 / 0.3 / 0.5 |
| Repeated posts | number of posts both engaged, any time |
| Network overlap | Jaccard of social-graph neighbourhoods |

`pair_score = 0.30*target + 0.35*sync + 0.20*posts + 0.15*network`, each component = value / reference capped at 1 (references in `config.COORDINATION`).
An edge exists if `pair_score >= 0.35`, at least 2 of the 3 behavioural signals pass their minimums, **and** synchronisation is one of them. Groups = Louvain communities of the
coordination graph (size >= 3, group score >= 0.30; group score = 0.7*mean pair score + 0.3*min(1, density/0.6)). Each group gets an auto-generated explanation from its actual statistics.
Pair scoring is sparse / chunked / vectorised - never an all-pairs Python loop.

**Threshold honesty.** Defaults were chosen by inspecting score distributions on the generated data (and require synchronisation after a first version without that rule produced
many false groups). They are tuned to synthetic data and must be re-validated on any other dataset.

## 6. Models
1. **Isolation Forest** - unsupervised anomaly score (no labels).
2. **Random Forest** - supervised, stratified 75/25 account-level split, `class_weight="balanced_subsample"`, F1-optimal threshold chosen on training out-of-fold scores.
3. **Tabular baseline** - behaviour + temporal features only.
4. **Graph-enhanced** - baseline + graph features.
All compared on the same held-out accounts, plus repeated stratified splits (mean +/- std). Results are reported whichever way they fall.
SMOTE is deliberately not used (see `model_documentation.md`).

## 7. Risk score
`risk = 100 * (0.35*supervised + 0.20*anomaly + 0.25*coordination + 0.10*community + 0.10*behaviour)`. Supervised = out-of-fold RF probability (every account scored by a model that never
saw its label); anomaly robust-scaled median->p99; coordination / 0.7 capped; community = leave-one-out mean probability of other members / 0.4; behaviour = mean of 5 robust-scaled indicators.
Levels: Low <30, Moderate 30-49, Elevated 50-69, High 70-84, Critical >= 85 (configurable). It is an **investigation-priority score, not a calibrated probability**.

## 8. Explanations
Rule-based: an indicator is reported when the account is in the top/bottom 5% of the population for that feature; the sentence quotes the real value. Global feature importance is shown separately and
is not used to claim why one account was scored.
