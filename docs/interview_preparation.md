# Interview preparation - TrustGraph

> Be upfront: this is an **educational, synthetic-data** project. Say "on my synthetic dataset" before quoting any metric, and be ready to explain what would change on real data.

## A. Project explanation

**60 seconds.** "TrustGraph is a simulated platform-integrity tool. I generated a fake social network of 9,000 accounts with planted bots, fake accounts, spammers and coordinated groups, represented it as graphs in NetworkX,
engineered behavioural, temporal and graph features, and used Louvain communities, a coordination engine and two ML models to rank accounts for human review. A Streamlit app lets an investigator explore an account's neighbourhood
and see plain-English reasons for its risk score. I was careful about leakage, class imbalance and honest evaluation - for example the graph-enhanced model beat the baseline only modestly on my data, and I report that."

**2 minutes.** Add: the problem (coordinated accounts look normal individually), the four graphs, the coordination score (shared targets + timing synchronisation + repeated posts + network overlap, requiring synchronisation), the models (Isolation Forest, baseline RF, graph RF compared on the same held-out accounts and repeated splits),
the risk formula (supervised + anomaly + coordination + community + behaviour), out-of-fold scoring, and the decoys (friend cliques) that create realistic false positives.

**5 minutes (technical).** Walk the pipeline: generation -> validation -> graphs -> features -> Louvain -> coordination -> Isolation Forest -> RF comparison -> risk -> reports -> dashboard. For each stage name one design decision and one limitation
(see Q&A below). Close with what you would do next: temporal split, real-data validation, label-efficient methods, GNN.

## B. Graph theory (short answers)
* **Graph:** nodes (accounts) + edges (relationships). **Directed** edges have a direction (A follows B); **undirected** do not; **weighted** edges carry a number (interaction count).
* **Degree centrality:** how many connections a node has (normalised by n-1). Hubs/influencers score high.
* **Betweenness:** fraction of shortest paths passing through a node - brokers/bridges. Expensive (O(nm)), so I sample pivots on large graphs.
* **Closeness:** inverse average distance to others; I use a disconnected-safe, pivot-sampled version.
* **PageRank:** importance from being followed by important accounts (random-surfer model).
* **Clustering coefficient:** share of my neighbours that are connected to each other (triangles).
* **Community detection:** partitioning nodes into dense groups; Louvain greedily maximises modularity.

## C. Machine learning (short answers)
* **Isolation Forest:** random trees isolate outliers in fewer splits; score = average path length. No labels needed.
* **Random Forest:** many decorrelated decision trees voting; robust to scale and non-linearity; gives feature importance.
* **Unsupervised vs supervised:** the first finds unusual accounts without labels, the second learns from labelled examples.
* **Class imbalance:** ~2% positives -> accuracy is misleading; use PR-AUC, recall/precision, class weights.
* **Precision / recall / F1:** precision = flagged that are truly bad; recall = bad that are caught; F1 = harmonic mean. **ROC-AUC** = ranking quality across thresholds; **PR-AUC** is more informative when positives are rare.
* **Data leakage:** information at training time that would not exist at prediction time or that encodes the label (e.g. account_type, campaign_id).

## D. Coordinated behaviour
* **Shared-target analysis:** accounts that engage the same targets; Jaccard = |A and B| / |A or B|. Popular targets are excluded because everyone engages celebrities.
* **Temporal synchronisation:** same post engaged within 1/5/15 minutes by both accounts, counted over distinct posts.
* **Why graphs help:** coordination is a property of *relationships between* accounts. Per-account features can look normal; the pair/group structure exposes the pattern.
* **Community-level coordination:** I cluster the coordination graph to form groups and describe each with its actual statistics.

## E. Application
* **Streamlit** reruns the script on every interaction; I keep it fast with `st.cache_data`/`st.cache_resource` and by *reading* precomputed results.
* **NetworkX** builds the graphs; **Plotly** draws nodes/edges as scatter traces; node colour = risk level; clicks use Streamlit's plotly selection events with a selector fallback.
* **Investigation:** select an account -> profile, network, behaviour, coordination evidence, reasons, suggested action.
* **Risk score:** weighted sum of five 0-1 components x 100; configurable; an investigation-priority score, not a probability.

## F. Limitations
Synthetic data and planted patterns; few positives -> noisy metrics; thresholds tuned on synthetic data; benign friend circles look coordinated; adversaries adapt; features use a 90-day retrospective window (no temporal split);
computational limits (pivot sampling); human review is mandatory.

## 32 interview questions with answers
1. **Why use a graph for fraud detection?** Fraud is often relational - rings, farms and bot networks. Individual accounts can look normal; their connections and synchronised behaviour do not.
2. **What are your nodes and edges?** Accounts; follow, interaction and coordination relationships (separate graphs, plus an undirected union).
3. **Why four graphs?** Each answers a different question: directed follows (influence), weighted interactions (engagement strength), undirected union (communities), coordination (evidence-based links).
4. **How did you avoid O(n^2) pair comparisons?** Sparse incidence matrices and chunked matrix products for overlap, vectorised `searchsorted` for time windows, candidate filtering before exact scoring.
5. **Explain Jaccard similarity.** Intersection over union of two sets; 0 = disjoint, 1 = identical. It ignores set size dominance better than raw overlap counts.
6. **Why exclude very popular targets from overlap?** Many unrelated accounts engage them, so overlap is expected by chance and would swamp real coordination.
7. **Why did you require synchronisation for coordination edges?** The first version without it flagged friend groups; time-synchronised repeated behaviour is the defining trait of coordination and is hard for many independent users to produce.
8. **What are false positives in your data?** Friend cliques, power users, brand-new genuine accounts - they were planted on purpose.
9. **Why not use accuracy?** Predicting "normal" for all gives ~98% accuracy. I use PR-AUC, precision, recall, F1.
10. **Precision vs recall in fraud?** Low precision wastes reviewers and hurts users; low recall lets abuse continue. The threshold encodes that trade-off.
11. **How did you pick the decision threshold?** F1-optimal on training out-of-fold predictions, applied unchanged to the test set so the test set never influences it.
12. **Why not SMOTE?** Features are heavy-tailed counts and graph metrics; interpolated synthetic accounts are not realistic. I used class weights.
13. **How did you prevent leakage?** Excluded label-derived fields (`assert_no_leakage`), built `suspicious_neighbour_ratio` from the unsupervised model, scored accounts out-of-fold, held-out test set.
14. **Why is `suspicious_neighbour_ratio` safe?** It uses the Isolation Forest flag, which never saw labels.
15. **Did graph features help?** Report the actual numbers from your run: on my full seed-42 run PR-AUC was 0.884 vs 0.847 (single split) and 0.906 +/- 0.036 vs 0.859 +/- 0.022 across repeated splits - a modest gain; on the 1,000-account dev set the baseline was slightly better. No guarantee in general.
16. **Why might graph features not help?** Behaviour already separates most classes; few positives; graph features add noise; the planted structure is simple.
17. **What does Isolation Forest add?** Label-free ranking and a feature (neighbour flags). Alone it was much weaker than the supervised models, which is expected for diverse suspicious types.
18. **How is the risk score built and why those weights?** 0.35 supervised, 0.20 anomaly, 0.25 coordination, 0.10 community, 0.10 behaviour - judgement-based, configurable, and I report component correlations to show overlap. Not calibrated.
19. **How do you avoid double counting?** Coordination outputs are not model inputs; behaviour has a small weight; community uses leave-one-out probabilities; correlations are reported.
20. **Why out-of-fold probabilities?** Otherwise training accounts get optimistic scores from a model that memorised their labels.
21. **How do you explain a flag?** Rule-based reasons quoting real feature values and percentiles, coordination evidence per partner, component breakdown. Feature importance is global only.
22. **Why not SHAP?** Extra dependency; the rule-based reasons are transparent and enough here; SHAP is a reasonable extension.
23. **How are betweenness and closeness made scalable?** Pivot sampling (Brandes with k sources; BFS from k pivots) with exact computation for small graphs.
24. **What does Louvain optimise?** Modularity - density of edges inside communities versus expectation under a random graph.
25. **Is a dense community fraudulent?** No. Review priority is enrichment of flagged/coordinated accounts relative to the platform rate, not density.
26. **How do you handle isolated or zero-activity accounts?** Neutral defaults, zero-safe division, tests for those cases.
27. **How would this behave on real data?** Unknown: distributions, noise, label quality and adversaries differ; it needs retraining, validation, drift monitoring.
28. **What about temporal leakage?** Features use the whole 90-day window (retrospective). A deployed version must use only past data; next step is a temporal split.
29. **How is the dashboard efficient?** It reads saved results, caches data/graphs, and the explorer draws a capped neighbourhood (default 120 nodes).
30. **Why is human review mandatory?** Scores are priorities, not proof; errors affect real people; no automatic bans are implemented.
31. **What would you improve next?** Temporal split, probability calibration, SHAP, semi-supervised labelling, GNN (e.g. GraphSAGE), content signals, adversarial testing.
32. **Is this a graph neural network?** No - graph analytics plus classical ML on graph-derived features. Say so clearly.
