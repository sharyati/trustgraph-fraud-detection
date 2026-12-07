# Model documentation

| Model | Type | Input | Output |
|---|---|---|---|
| Isolation Forest | unsupervised anomaly detection | baseline + graph features (excluding `suspicious_neighbour_ratio`) | anomaly score 0-1 + top-3% flag |
| Random Forest (baseline) | supervised | behaviour + temporal features | suspicious probability |
| Random Forest (graph-enhanced) | supervised | baseline + graph features | suspicious probability |

## Training and evaluation protocol
* Account-level, stratified 75/25 split, fixed seed; the same test accounts for every model.
* Pipeline: median imputation -> RandomForest (300 trees, `min_samples_leaf=2`, `class_weight="balanced_subsample"`).
* Decision threshold = F1-optimal on **training out-of-fold** scores, then applied unchanged to the test set (the test set never influences the threshold).
* Metrics: precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion matrix, precision@k. Accuracy is reported but not used for judgement.
* Because the test set has few positives, the comparison is repeated on several stratified splits (mean +/- std).
* Risk scores use **out-of-fold** probabilities for every account (5-fold), so no account is scored by a model that trained on its label.

## Class imbalance
Suspicious accounts are a few percent of the population. We use cost-sensitive learning (`balanced_subsample`) rather than SMOTE: our features are heavy-tailed counts, ratios and graph metrics,
and linear interpolation between two accounts produces synthetic accounts that cannot exist (e.g. half a community), which can blur the structure we are trying to learn.

## Leakage controls
No label-derived column is a feature (`assert_no_leakage` raises). Graph features are computed from the whole 90-day window - a *retrospective* analysis. A deployed system must compute
features only from past data; a temporal split (train on weeks 1-8, test on weeks 9-12) is the recommended next step and is listed under future improvements.

## Is a graph neural network used?
No. This project uses **graph analytics** (centrality, communities, overlap) and **graph-derived features in classical models**. A GNN (e.g. GraphSAGE) would need PyTorch Geometric
and is intentionally left out to keep installation simple on Apple Silicon.

## Known limitations
Synthetic data; planted patterns cleaner than reality; few positives; thresholds tuned on synthetic data; graph features may add little when behaviour already separates classes - the app reports whichever result occurs.
