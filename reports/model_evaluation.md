# Machine Learning Evaluation Report

> **Educational, synthetic-data simulation.** TrustGraph is not a real Meta/Instagram/X detection system. Metrics describe performance on generated data and say nothing about real-world accuracy. Risk scores prioritise human review; they are not proof of misconduct.

Held-out test set: **250** accounts, **15** synthetic suspicious.

## Metrics (primary split)

| model                           |   accuracy |   precision |   recall |    f1 |   roc_auc |   pr_auc |   threshold |
|:--------------------------------|-----------:|------------:|---------:|------:|----------:|---------:|------------:|
| Tabular baseline (no graph)     |      0.984 |       0.923 |    0.800 | 0.857 |     0.995 |    0.944 |       0.606 |
| Graph-enhanced                  |      0.980 |       0.857 |    0.800 | 0.828 |     0.993 |    0.932 |       0.411 |
| Isolation Forest (unsupervised) |      0.940 |       0.500 |    0.200 | 0.286 |     0.876 |    0.404 |       0.643 |

## Confusion matrices

- **Tabular baseline (no graph)**: TN=234, FP=1, FN=3, TP=12
- **Graph-enhanced**: TN=233, FP=2, FN=3, TP=12
- **Isolation Forest (unsupervised)**: TN=232, FP=3, FN=12, TP=3

## Repeated stratified splits (mean, std)

| model                       |   roc_auc_mean |   roc_auc_std |   pr_auc_mean |   pr_auc_std |   f1_mean |   f1_std |   precision_mean |   precision_std |   recall_mean |   recall_std |
|:----------------------------|---------------:|--------------:|--------------:|-------------:|----------:|---------:|-----------------:|----------------:|--------------:|-------------:|
| Graph-enhanced              |          0.997 |         0.002 |         0.970 |        0.017 |     0.902 |    0.032 |            0.947 |           0.052 |         0.867 |        0.082 |
| Tabular baseline (no graph) |          0.996 |         0.004 |         0.952 |        0.037 |     0.862 |    0.079 |            0.865 |           0.114 |         0.867 |        0.082 |

## Feature importance (graph-enhanced RF, held-out permutation importance)

| feature                  |   impurity_importance |   permutation_importance |   permutation_std |
|:-------------------------|----------------------:|-------------------------:|------------------:|
| interaction_count        |                0.1752 |                   0.0325 |            0.0041 |
| unique_targets           |                0.1296 |                   0.0255 |            0.0020 |
| avg_interactions_per_day |                0.1242 |                   0.0149 |            0.0034 |
| neighbour_count          |                0.0973 |                  -0.0066 |            0.0063 |
| active_hours_count       |                0.0848 |                  -0.0032 |            0.0024 |
| out_degree               |                0.0733 |                  -0.0006 |            0.0038 |
| betweenness_centrality   |                0.0437 |                  -0.0032 |            0.0034 |
| degree_centrality        |                0.0390 |                  -0.0066 |            0.0026 |
| total_degree             |                0.0327 |                  -0.0050 |            0.0033 |
| hour_concentration       |                0.0305 |                  -0.0031 |            0.0020 |
| avg_interval_min         |                0.0266 |                   0.0002 |            0.0024 |
| local_density            |                0.0211 |                  -0.0021 |            0.0029 |

## How to read this

- Accuracy is dominated by the normal majority and is not the headline metric.
- A false positive is a genuine account flagged; a false negative is a suspicious account missed.
- Importance is global and does not explain any single account's score.
