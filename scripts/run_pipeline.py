"""Run the whole TrustGraph pipeline with ONE command.

    python scripts/run_pipeline.py --size dev            # ~1,000 accounts, finishes in well under a minute
    python scripts/run_pipeline.py --size full           # ~9,000 accounts
    python scripts/run_pipeline.py --size dev --seed 7 --output-dir ~/trustgraph_out --tune
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

import config
from analysis.community_analysis import analyse_communities
from analysis.community_detection import detect_communities
from analysis.coordination_detection import detect_coordination, evaluate_groups
from analysis.report_generation import generate_reports
from analysis.risk_explanations import build_explanations
from analysis.risk_scoring import component_correlations, compute_risk_scores
from data_generation.generate_dataset import generate_dataset, load_raw
from data_generation.validate_dataset import validate_dataset
from features.feature_pipeline import add_suspicious_neighbour_ratio, build_feature_table
from graph.build_graph import build_all_graphs, build_coordination_graph
from models.isolation_forest import fit_isolation_forest
from models.model_comparison import run_comparison
from models.random_forest import oof_probabilities, prepare


class Timer:
    def __init__(self): self.t0 = time.time(); self.log = {}
    def step(self, n, total, name):
        print(f"[{n:>2}/{total}] {name} ...", flush=True)
        self.cur = (name, time.time())
    def done(self, extra=""):
        name, t = self.cur
        self.log[name] = round(time.time() - t, 2)
        print(f"       done in {self.log[name]:.1f}s {extra}", flush=True)


def run(size="dev", seed=config.DEFAULT_SEED, output_dir=None, tune=False, generate=True, verbose=True, **overrides) -> dict:
    paths = config.get_paths(output_dir).ensure()
    T, N = Timer(), 12
    print(f"TrustGraph pipeline | size={size} seed={seed} output={paths.base}")

    T.step(1, N, "Generate synthetic data")
    raw = generate_dataset(size, seed, paths, **overrides) if generate else load_raw(paths)
    T.done(f"({len(raw['users']):,} accounts, {len(raw['interactions']):,} interactions)")
    users = raw["users"]

    T.step(2, N, "Validate dataset"); validate_dataset(raw, paths.reports / "data_quality_report.md"); T.done()

    T.step(3, N, "Build graphs"); graphs = build_all_graphs(raw)
    T.done(f"(follow {graphs['follow'].number_of_edges():,} edges, social {graphs['social'].number_of_edges():,})")

    T.step(4, N, "Detect communities (Louvain)")
    com = detect_communities(graphs["social"], seed); T.done(f"({com.community_id.nunique()} communities)")

    T.step(5, N, "Detect coordinated behaviour")
    coord = detect_coordination(users, raw["interactions"], graphs["social"], seed=seed)
    graphs["coordination"] = build_coordination_graph(users, coord["pairs"].rename(columns={}))
    group_eval = evaluate_groups(coord["groups"], raw["ground_truth_groups"], users)
    T.done(f"({len(coord['groups'])} groups, {len(coord['pairs'])} coordinated pairs)")

    T.step(6, N, "Engineer behaviour, temporal and graph features")
    feats = build_feature_table(raw, graphs, com, seed); T.done(f"({feats.shape[1]} columns)")

    T.step(7, N, "Isolation Forest (unsupervised) + suspicious-neighbour feature")
    iso, anomaly = fit_isolation_forest(feats, seed=seed)
    feats = add_suspicious_neighbour_ratio(feats, graphs["social"], anomaly.index[anomaly.anomaly_flag])
    joblib.dump(iso, paths.models / "isolation_forest.joblib"); T.done()
    feats.to_csv(paths.processed / "account_features.csv")

    T.step(8, N, "Train and compare models (baseline vs graph-enhanced)")
    labels = users.set_index("user_id").is_synthetic_suspicious
    cmp_ = run_comparison(feats, labels, seed, tune, anomaly=anomaly, paths=paths)
    fitted = cmp_.pop("fitted")
    g_ = cmp_["models"]["Graph-enhanced"]
    T.done(f"(graph-enhanced PR-AUC {g_['pr_auc']:.3f}, baseline {cmp_['models']['Tabular baseline (no graph)']['pr_auc']:.3f})")

    T.step(9, N, "Out-of-fold probabilities + risk scores + explanations")
    proba = pd.Series(oof_probabilities(prepare(feats, config.GRAPH_ENHANCED_FEATURES), labels.reindex(feats.index), seed), index=feats.index)
    coord_acc = coord["accounts"]
    risk = compute_risk_scores(feats, anomaly.anomaly_score, proba, coord_acc.set_index("user_id").coordination_score)
    u = users.set_index("user_id")
    scores = pd.DataFrame({
        "username": u.username, "follower_count": feats.follower_count, "following_count": feats.following_count,
        "account_age_days": feats.account_age_days, "interaction_count": feats.interaction_count, "community_id": feats.community_id,
        "anomaly_score": anomaly.anomaly_score, "suspicious_probability": proba,
        "coordination_score": coord_acc.set_index("user_id").coordination_score,
        "coordination_group_id": coord_acc.set_index("user_id").coordination_group_id,
    }).join(risk)
    expl = build_explanations(feats, scores, coord_acc)
    scores = scores.join(expl)
    test_ids = set(cmp_["split"]["test"])
    scores["split"] = np.where(scores.index.isin(test_ids), "test", "train")
    scores["eval_account_type"] = u.account_type
    scores["eval_is_suspicious"] = labels
    scores.index.name = "user_id"
    scores.to_csv(paths.processed / "account_risk_scores.csv")
    corr = component_correlations(risk); corr.to_csv(paths.processed / "risk_component_correlations.csv")
    T.done(f"({(scores.risk_score >= config.FLAG_THRESHOLD).sum()} accounts at Elevated+ risk)")

    T.step(10, N, "Community analysis")
    se = pd.DataFrame(list(graphs["social"].edges()), columns=["a", "b"])
    comm = analyse_communities(users, com, se, raw["interactions"], scores, coord_acc, feats)
    comm.to_csv(paths.processed / "community_results.csv", index=False)
    com.to_csv(paths.processed / "community_membership.csv", index=False)
    coord_acc.to_csv(paths.processed / "coordination_results.csv", index=False)
    cg = coord["groups"].copy()
    if len(cg):
        sus = set(users.loc[users.is_synthetic_suspicious == 1, "user_id"])
        cg["purity"] = [np.mean([m in sus for m in r.split("|")]) for r in cg.members]          # evaluation only
    coord["pairs"].to_csv(paths.processed / "coordination_pairs.csv", index=False)
    cg.to_csv(paths.processed / "coordination_groups.csv", index=False)
    T.done(f"({int(comm.suspicious_community.sum())} communities flagged for review)")

    T.step(11, N, "Save model results")
    pd.DataFrame(cmp_["repeated"]).to_csv(paths.processed / "model_comparison.csv", index=False)
    pd.DataFrame(cmp_["importance"]["Graph-enhanced"]).to_csv(paths.processed / "feature_importance.csv", index=False)
    split = cmp_.pop("split")
    (paths.models / "train_test_split.json").write_text(json.dumps(split))
    cmp_["group_evaluation"] = group_eval
    (paths.models / "evaluation_results.json").write_text(json.dumps(cmp_, indent=1))
    cmp_["split"] = split
    T.done()

    T.step(12, N, "Generate reports")
    ctx = dict(raw=raw, risk=scores, features=feats, communities=comm, coord_groups=cg, group_eval=group_eval, models=cmp_,
               repeated=cmp_["repeated"], truth=raw["ground_truth_groups"], n_users=len(users), n_follows=len(raw["follows"]),
               density=graphs["follow"].number_of_edges() / (len(users) * (len(users) - 1)), n_communities=com.community_id.nunique())
    written = generate_reports(ctx, paths)
    T.done(f"({len(written)} reports)")

    meta = dict(size=size, seed=seed, overrides=overrides, tune=tune, seconds=T.log, total_seconds=round(time.time() - T.t0, 1),
                python=platform.python_version(), platform=platform.platform(), n_users=len(users),
                finished=pd.Timestamp.now().isoformat(timespec="seconds"))
    (paths.processed / "pipeline_metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"\nPipeline finished in {meta['total_seconds']}s. Launch the dashboard with:  streamlit run app.py")
    return dict(raw=raw, graphs=graphs, features=feats, scores=scores, communities=comm, coord=coord, models=cmp_, fitted=fitted, meta=meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=list(config.PRESETS), default="dev", help="dev = ~1k accounts, full = ~9k accounts")
    ap.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    ap.add_argument("--output-dir", default=None, help="where data/, models/ and reports/ are written (default: project folder)")
    ap.add_argument("--tune", action="store_true", help="small grid search for the Random Forest (slower)")
    ap.add_argument("--skip-generation", action="store_true", help="reuse existing data/raw CSVs")
    ap.add_argument("--n-users", type=int); ap.add_argument("--n-follows", type=int)
    ap.add_argument("--n-interactions", type=int); ap.add_argument("--n-suspicious", type=int); ap.add_argument("--n-groups", type=int)
    a = ap.parse_args()
    ov = {k: v for k, v in dict(n_users=a.n_users, n_follows=a.n_follows, n_interactions=a.n_interactions,
                                 n_suspicious=a.n_suspicious, n_groups=a.n_groups).items() if v is not None}
    run(a.size, a.seed, a.output_dir, a.tune, generate=not a.skip_generation, **ov)
