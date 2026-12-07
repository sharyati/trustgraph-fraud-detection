# Community & Coordination Report

> **Educational, synthetic-data simulation.** TrustGraph is not a real Meta/Instagram/X detection system. Metrics describe performance on generated data and say nothing about real-world accuracy. Risk scores prioritise human review; they are not proof of misconduct.

## Highest review-priority communities

|   community_id |    size |   internal_density |   flagged_accounts |   coordinated_accounts |   avg_risk_score |   review_priority |   gt_suspicious_pct |
|---------------:|--------:|-------------------:|-------------------:|-----------------------:|-----------------:|------------------:|--------------------:|
|          8.000 |  45.000 |              0.183 |             12.000 |                 13.000 |           26.794 |             0.784 |               0.311 |
|          7.000 |  49.000 |              0.168 |              7.000 |                 15.000 |           20.536 |             0.584 |               0.163 |
|          5.000 |  50.000 |              0.150 |              9.000 |                  8.000 |           21.043 |             0.466 |               0.180 |
|          6.000 |  49.000 |              0.139 |              6.000 |                  6.000 |           15.058 |             0.285 |               0.122 |
|          2.000 | 157.000 |              0.048 |              0.000 |                  6.000 |            4.834 |             0.065 |               0.013 |
|          1.000 | 183.000 |              0.046 |              5.000 |                  9.000 |            6.843 |             0.054 |               0.033 |
|          4.000 | 123.000 |              0.063 |              2.000 |                  2.000 |            5.491 |             0.050 |               0.024 |
|          3.000 | 153.000 |              0.052 |              2.000 |                  2.000 |            6.642 |             0.048 |               0.033 |
|          0.000 | 189.000 |              0.044 |              4.000 |                  7.000 |            7.137 |             0.048 |               0.037 |
|          9.000 |   1.000 |              0.000 |              0.000 |                  0.000 |           20.310 |             0.000 |               0.000 |
|         10.000 |   1.000 |              0.000 |              0.000 |                  0.000 |           20.880 |             0.000 |               0.000 |

_`gt_suspicious_pct` uses synthetic ground truth for evaluation only._

## Why investigate

- **Community 8** (45 accounts): 12 of 45 members (26.7%) have Elevated+ risk, 5.7x the platform rate; 13 members belong to coordination groups (4.2x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 7** (49 accounts): 7 of 49 members (14.3%) have Elevated+ risk, 3.0x the platform rate; 15 members belong to coordination groups (4.5x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 5** (50 accounts): 9 of 50 members (18.0%) have Elevated+ risk, 3.8x the platform rate; 8 members belong to coordination groups (2.4x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 6** (49 accounts): 6 of 49 members (12.2%) have Elevated+ risk, 2.6x the platform rate; 6 members belong to coordination groups (1.8x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 2** (157 accounts): 6 members belong to coordination groups (0.6x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 1** (183 accounts): 5 of 183 members (2.7%) have Elevated+ risk, 0.6x the platform rate; 9 members belong to coordination groups (0.7x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 4** (123 accounts): 2 of 123 members (1.6%) have Elevated+ risk, 0.3x the platform rate; 2 members belong to coordination groups (0.2x the platform rate). Dense communities can be genuine friend groups - verify with human review.
- **Community 3** (153 accounts): 2 of 153 members (1.3%) have Elevated+ risk, 0.3x the platform rate; 2 members belong to coordination groups (0.2x the platform rate). Dense communities can be genuine friend groups - verify with human review.

## Coordination groups

- TG-001: 8 accounts; average target-set overlap (Jaccard) 28%; synchronised on 8.5 posts per pair within 15 min; 18 targets engaged by at least half of the members; internal coordination density 100%; group score 0.88.
- TG-002: 8 accounts; average target-set overlap (Jaccard) 28%; synchronised on 7.3 posts per pair within 15 min; 13 targets engaged by at least half of the members; internal coordination density 96%; group score 0.83.
- TG-003: 10 accounts; average target-set overlap (Jaccard) 13%; synchronised on 9.1 posts per pair within 15 min; 28 targets engaged by at least half of the members; internal coordination density 100%; group score 0.82.
- TG-004: 5 accounts; average target-set overlap (Jaccard) 18%; synchronised on 8.2 posts per pair within 15 min; 10 targets engaged by at least half of the members; internal coordination density 100%; group score 0.80.
- TG-005: 6 accounts; average target-set overlap (Jaccard) 19%; synchronised on 6.3 posts per pair within 15 min; 17 targets engaged by at least half of the members; internal coordination density 100%; group score 0.76.
- TG-006: 7 accounts; average target-set overlap (Jaccard) 47%; synchronised on 3.8 posts per pair within 15 min; 6 targets engaged by at least half of the members; internal coordination density 62%; group score 0.75.
- TG-007: 5 accounts; average target-set overlap (Jaccard) 46%; synchronised on 3.9 posts per pair within 15 min; 4 targets engaged by at least half of the members; internal coordination density 80%; group score 0.72.
- TG-008: 8 accounts; average target-set overlap (Jaccard) 10%; synchronised on 5.6 posts per pair within 15 min; 34 targets engaged by at least half of the members; internal coordination density 64%; group score 0.69.
- TG-009: 5 accounts; average target-set overlap (Jaccard) 29%; synchronised on 3.6 posts per pair within 15 min; 5 targets engaged by at least half of the members; internal coordination density 70%; group score 0.67.
- TG-010: 6 accounts; average target-set overlap (Jaccard) 47%; synchronised on 3.9 posts per pair within 15 min; 4 targets engaged by at least half of the members; internal coordination density 47%; group score 0.66.

## Evaluation against planted groups

- n_detected_groups: 10
- n_planted_groups: 6
- mean_group_purity: 0.600
- planted_members_found: 45
- planted_members_total: 47
- planted_member_recall: 0.957
- detected_members: 68
- detected_member_precision: 0.662
- mean_best_jaccard_per_planted_group: 0.954
- planted_groups_recovered_jaccard_ge_0_5: 6