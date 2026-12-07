"""TrustGraph central configuration.

Every threshold, weight and size lives here so that nothing is a hidden magic number.
Change a value here and re-run `python scripts/run_pipeline.py` to see its effect.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# Dataset presets (all configurable from the command line)
# --------------------------------------------------------------------------------------
PRESETS = {
    "dev": dict(n_users=1000, n_follows=5000, n_interactions=10000, n_suspicious=60, n_groups=6),
    "full": dict(n_users=9000, n_follows=75000, n_interactions=150000, n_suspicious=150, n_groups=15),
}
WINDOW_DAYS = 90                       # simulated activity period
OBS_END = "2025-12-31 23:59:00"        # fixed "today" of the simulation -> reproducible
DEFAULT_SEED = 42

ACCOUNT_TYPES = ["normal", "fake", "bot", "spam", "coordinated"]
INTERACTION_TYPES = ["like", "comment", "share", "mention"]
TOPICS = ["Technology", "Fitness", "Food", "Travel", "Music", "Gaming", "Fashion", "Finance", "Sports", "Art"]

# --------------------------------------------------------------------------------------
# Leakage prevention: these fields are NEVER allowed as model inputs
# --------------------------------------------------------------------------------------
LEAKAGE_FIELDS = [
    "is_synthetic_suspicious", "account_type", "group_id", "group_type",
    "synthetic_campaign_id", "campaign_id", "eval_account_type", "eval_is_suspicious",
]

# --------------------------------------------------------------------------------------
# Feature groups (see docs/data_dictionary.md for each definition)
# --------------------------------------------------------------------------------------
BEHAVIOUR_FEATURES = [
    "account_age_days", "follower_count", "following_count", "follower_following_ratio", "post_count",
    "profile_completeness", "verified_status", "bio_length", "interaction_count", "avg_interactions_per_day",
    "unique_targets", "repeated_target_pct", "active_hours_count", "hour_concentration",
    "comment_share", "mention_share",
]
TEMPORAL_FEATURES = [
    "avg_interval_min", "std_interval_min", "median_interval_min", "interval_cv_short",
    "short_gap_ratio", "max_events_10min", "unusual_hours_pct",
]
GRAPH_FEATURES = [
    "in_degree", "out_degree", "total_degree", "degree_centrality", "betweenness_centrality",
    "closeness_centrality", "pagerank", "clustering_coefficient", "neighbour_count", "avg_neighbour_degree",
    "local_density", "reciprocity_ratio", "interaction_in_degree", "interaction_in_weight",
    "shared_target_ratio", "neighbourhood_overlap", "community_size", "suspicious_neighbour_ratio",
    "neighbour_timing_similarity",
]
BASELINE_FEATURES = BEHAVIOUR_FEATURES + TEMPORAL_FEATURES          # Model 3 (no graph information)
GRAPH_ENHANCED_FEATURES = BASELINE_FEATURES + GRAPH_FEATURES        # Model 4
# The unsupervised Isolation Forest cannot use suspicious_neighbour_ratio (that feature is *built from* its output)
ISOLATION_FEATURES = BASELINE_FEATURES + [f for f in GRAPH_FEATURES if f != "suspicious_neighbour_ratio"]

# --------------------------------------------------------------------------------------
# Graph feature settings
# --------------------------------------------------------------------------------------
GRAPH = dict(
    betweenness_pivots=150,        # sampled pivots for approximate betweenness (exact below `exact_below` nodes)
    closeness_pivots=200,
    exact_below=1500,
    overlap_neighbour_sample=25,
    louvain_resolution=1.0,
    shared_target_min_sources=3,   # a target is "shared" if >= this many distinct accounts engage it
)

# --------------------------------------------------------------------------------------
# Coordination engine (documented in docs/methodology.md)
# --------------------------------------------------------------------------------------
COORDINATION = dict(
    windows_min=(1, 5, 15),            # synchronisation windows in minutes
    window_weights=(0.2, 0.3, 0.5),    # tight windows are stronger evidence, but loose ones still count
    min_shared_targets=4,              # candidate filter: >= 4 shared interaction targets ...
    min_target_jaccard=0.10,           # ... and Jaccard >= 0.10
    min_shared_posts=3,                # candidate filter: >= 3 shared posts
    min_synced_posts=3,                # candidate filter: synchronised on >= 3 distinct posts
    max_item_sources_frac=0.03,        # targets/posts engaged by > 3% of accounts are "too popular to be informative"
    max_item_sources_floor=25,
    weights=dict(target=0.30, sync=0.35, post=0.20, network=0.15),   # must sum to 1
    jaccard_ref=0.35,                  # Jaccard at which the target component saturates
    sync_saturation=8.0,               # weighted synchronised posts at which the sync component saturates
    post_saturation=8.0,               # shared posts at which the post component saturates
    network_ref=0.25,                  # neighbourhood Jaccard at which the network component saturates
    edge_score_threshold=0.35,         # keep a pair as a coordination edge if score >= this ...
    min_evidence=2,                    # ... AND at least 2 of the 3 behavioural signals pass their candidate filter
    require_sync=True,                 # ... AND one of them must be time-synchronisation (coordination = acting together in time)
    min_group_size=3,
    group_score_threshold=0.30,
)

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
ISOLATION = dict(contamination=0.03, n_estimators=300)
RANDOM_FOREST = dict(n_estimators=300, min_samples_leaf=2, max_features="sqrt", class_weight="balanced_subsample")
TEST_SIZE = 0.25
CV_FOLDS = 5
COMPARISON_REPEATS = 5

# --------------------------------------------------------------------------------------
# Risk scoring (investigation-prioritisation score, NOT a calibrated probability)
# --------------------------------------------------------------------------------------
RISK_WEIGHTS = dict(supervised=0.35, anomaly=0.20, coordination=0.25, community=0.10, behaviour=0.10)
RISK_LEVELS = [(0, 30, "Low"), (30, 50, "Moderate"), (50, 70, "Elevated"), (70, 85, "High"), (85, 101, "Critical")]
COORD_SATURATION = 0.7                # account coordination score at which the risk component reaches 1
FLAG_THRESHOLD = 50                    # "flagged" = Elevated risk or above
LEVEL_ORDER = ["Low", "Moderate", "Elevated", "High", "Critical"]
BEHAVIOUR_INDICATORS = ["repeated_target_pct", "regularity", "short_gap_ratio", "unusual_hours_pct", "avg_interactions_per_day"]


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
@dataclass
class Paths:
    base: Path

    @property
    def raw(self) -> Path: return self.base / "data" / "raw"
    @property
    def processed(self) -> Path: return self.base / "data" / "processed"
    @property
    def reports(self) -> Path: return self.base / "reports"
    @property
    def models(self) -> Path: return self.base / "models" / "saved"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.reports, self.models):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(output_dir: str | os.PathLike | None = None) -> Paths:
    """Output location: explicit argument > TRUSTGRAPH_OUTPUT env var > project root."""
    base = Path(output_dir or os.environ.get("TRUSTGRAPH_OUTPUT") or ROOT)
    return Paths(base.resolve())
