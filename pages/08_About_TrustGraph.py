import streamlit as st

from visualization import theme as ui

ui.header("About TrustGraph", "Objectives, method, limitations and ethics")
ui.note("<b>Educational, synthetic-data simulation.</b> TrustGraph is NOT an actual Meta, Instagram, X or other platform detection system and cannot "
        "identify real fake accounts. Synthetic model scores are not production fraud-detection accuracy.", warn=True)
st.markdown("""
### Objective
Show how **graph analytics** and **graph-derived machine-learning features** help a platform-integrity team find suspicious accounts and
coordinated behaviour that account-by-account checks can miss, and how to turn model output into explainable investigation queues.

### Graph methodology
Four NetworkX graphs: **follow** (directed), **interaction** (weighted directed), **social** (undirected union, used for Louvain communities and centrality)
and **coordination** (edges only where several independent behavioural signals agree). Heavy metrics (betweenness, closeness) use pivot sampling on large graphs.

### Synthetic dataset
SocialSphere: normal, fake, bot, spam and coordinated populations with overlapping distributions, deliberate look-alikes (new genuine users, influencers,
power users, tight friend circles) and planted campaigns. Seeded and reproducible.

### Algorithms
Louvain community detection - Jaccard shared-target overlap - temporal synchronisation windows (1/5/15 min) - Isolation Forest - Random Forest
(baseline vs graph-enhanced) - out-of-fold probabilities - weighted risk score with transparent, rule-based explanations.
This is *graph analytics + classical ML with graph features*. It is **not** a graph neural network.

### Limitations
Synthetic data; planted patterns are cleaner than reality; few positive examples make metrics noisy; thresholds were tuned on synthetic data;
benign groups (friend circles) can look coordinated; adversaries adapt; models do not transfer to real platforms without retraining and validation.

### Ethics
Decision support only. **Human review is mandatory.** No account is suspended automatically. Scores are not proof of misconduct and are not calibrated probabilities.
Ground-truth labels are used only for training the supervised model and for retrospective evaluation - never as features.

### Reproduce
```bash
python scripts/run_pipeline.py --size dev     # about a minute
streamlit run app.py
```
""")
