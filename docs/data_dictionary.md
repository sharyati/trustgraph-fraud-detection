# Data dictionary

## Raw files (`data/raw/`)
| File | Columns |
|---|---|
| users.csv | user_id, username, account_created_at, account_age_days, follower_count, following_count, post_count, profile_completeness (0-1), verified_status, account_type*, activity_score, average_daily_interactions, active_hours, bio_length, is_synthetic_suspicious* |
| follows.csv | source_user_id, target_user_id, follow_timestamp, follow_type (standard / suggested / follow_back) |
| interactions.csv | interaction_id, source_user_id, target_user_id, post_id, interaction_type (like/comment/share/mention), interaction_timestamp, campaign_id* |
| posts.csv | post_id, creator_user_id, created_at, topic, engagement_count |
| campaigns.csv | campaign_id, campaign_type, start_time, end_time, campaign_description, participating_accounts (pipe-separated) |
| ground_truth_groups.csv* | group_id, user_id, group_type, synthetic_campaign_id |

`*` = ground truth. Never a model input (target leakage). `follower_count`/`following_count` are the *platform-reported* totals; the follow graph is a sampled subset. `average_daily_interactions`, `active_hours`, `activity_score` and `post_count` are derived from the generated events.

## Engineered features (`account_features.csv`)
### Behaviour
| Feature | Definition |
|---|---|
| account_age_days, follower_count, following_count, post_count, profile_completeness, verified_status, bio_length | from users.csv |
| follower_following_ratio | followers / following (0 if following = 0) |
| interaction_count | interactions made in the 90-day window |
| avg_interactions_per_day | interaction_count / min(account age, 90) |
| unique_targets | distinct accounts interacted with |
| repeated_target_pct | share of interactions aimed at targets engaged >= 2 times |
| active_hours_count | distinct hours of day with activity (0-24) |
| hour_concentration | Herfindahl index of the 24-hour profile (1 = single hour, 0.04 = uniform) |
| comment_share, mention_share | share of interactions that are comments / mentions |
### Temporal
| Feature | Definition |
|---|---|
| avg / std / median_interval_min | statistics of gaps between consecutive interactions (window length if < 2 interactions) |
| interval_cv_short | robust variation of within-session gaps (< 6h): 1.4826*MAD/median. ~1 = random, ~0 = clockwork (1.0 if < 3 short gaps) |
| short_gap_ratio | share of gaps <= 5 minutes |
| max_events_10min | most interactions in any 10-minute window |
| unusual_hours_pct | share of interactions between 00:00 and 05:00 |
### Graph
| Feature | Graph | Definition |
|---|---|---|
| in_degree, out_degree, total_degree | follow | follower / following links in the graph; degree_centrality = total/(n-1) |
| betweenness_centrality | social | share of shortest paths through the node (pivot-sampled for large graphs) |
| closeness_centrality | social | reachability / average distance (pivot-sampled; disconnected-safe) |
| pagerank | follow | PageRank, alpha 0.85 |
| clustering_coefficient | social | 2T / (d(d-1)) |
| neighbour_count, avg_neighbour_degree | social | degree and mean neighbour degree |
| local_density | social | (d + T) / (d(d+1)/2), density of the ego network |
| reciprocity_ratio | follow | share of followees that follow back |
| interaction_in_degree / weight | interaction | distinct accounts / total interactions received |
| shared_target_ratio | interaction | share of my targets engaged by >= 3 accounts |
| neighbourhood_overlap | social | mean Jaccard between my neighbour set and 25 sampled neighbours' sets |
| community_id / community_size | social | Louvain community (id not used by models; size is) |
| suspicious_neighbour_ratio | social | share of neighbours flagged by the unsupervised Isolation Forest |
| neighbour_timing_similarity | social | mean cosine similarity of 24h activity profiles with neighbours |

## Target leakage - why these fields are forbidden
* `is_synthetic_suspicious`, `account_type`: they are the label (or a recoding).
* `group_id`, `group_type`, `synthetic_campaign_id`: exist only for planted suspicious accounts.
* `interactions.campaign_id`: non-empty only for planted campaign events.
A model given any of them would score ~100% without learning behaviour or structure.
