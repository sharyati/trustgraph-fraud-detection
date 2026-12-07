# Architecture

```
scripts/run_pipeline.py  --->  data/raw/*.csv  --->  graphs  --->  features  --->  models  --->  risk scores  --->  reports
                                                        |                                                         |
                                                        +--> communities --> coordination engine                  v
                                                                                                          app.py + pages/ (read-only)
```

| Layer | Folder | Responsibility |
|---|---|---|
| Data generation | `data_generation/` | Seeded synthetic SocialSphere data (users, follows, interactions, posts, campaigns, ground truth) + validation |
| Graph | `graph/` | Build 4 NetworkX graphs, efficient metrics (pivot sampling), neighbourhood extraction for the explorer |
| Features | `features/` | Behaviour, temporal and graph features; leakage guard |
| Analysis | `analysis/` | Louvain communities, coordination engine, risk scoring, explanations, report generation |
| Models | `models/` | Isolation Forest, Random Forest, evaluation, baseline-vs-graph comparison |
| UI | `app.py`, `pages/`, `visualization/` | Streamlit dashboard; only *reads* saved results |
| Quality | `tests/` | 34 pytest tests including app start-up on every page |

## Design decisions
* **One pipeline, many readers.** Expensive work happens once in `run_pipeline.py`; the dashboard loads CSV/JSON and caches graph construction with `st.cache_resource`.
* **Configuration in one file** (`config.py`): thresholds, weights, feature lists, presets.
* **Labels are fenced off.** Ground truth lives in `users.csv` / `ground_truth_groups.csv`; it is joined only for (a) training the supervised model's *target* and (b) retrospective evaluation columns prefixed `eval_`. `assert_no_leakage` guards every model input.
* **Efficiency.** Sparse-matrix products for overlap (chunked), vectorised `searchsorted` for synchronisation, pivot-sampled betweenness/closeness, one triangle count for clustering + density, explorer draws only a capped neighbourhood.
* **Resilience.** The dashboard shows a friendly instruction page if outputs are missing; every feature function handles empty inputs, zero denominators and isolated nodes (tested).

## Output files
`data/processed/`: `account_features.csv`, `community_membership.csv`, `community_results.csv`, `coordination_results.csv`, `coordination_groups.csv`,
`coordination_pairs.csv`, `account_risk_scores.csv`, `feature_importance.csv`, `model_comparison.csv`, `risk_component_correlations.csv`, `pipeline_metadata.json`.
`models/saved/`: `isolation_forest.joblib`, `random_forest_baseline.joblib`, `random_forest_graph.joblib`, `evaluation_results.json`, `train_test_split.json`.
`reports/`: data quality, network overview, suspicious accounts, community intelligence, model evaluation, business insights, investigation summary.
