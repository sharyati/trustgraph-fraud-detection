# TrustGraph - Detecting Fake Accounts and Coordinated Behaviour Using Graph Machine Learning

> **Educational, synthetic-data simulation.** TrustGraph is *not* a Meta, Instagram or X detection system and cannot identify real fake accounts.
> Metrics describe synthetic data only. Risk scores prioritise **human review**; nothing is ever suspended automatically.

## 1. Overview
A fictional platform, **SocialSphere**, has ~9,000 accounts: genuine users plus fake accounts, bots, spammers and coordinated groups. TrustGraph represents accounts and their
follows/interactions as graphs, engineers behavioural + temporal + graph features, finds communities and coordinated groups, scores accounts with Isolation Forest and Random Forest models,
and gives an investigator an interactive dashboard with plain-English explanations.

## 2. Problem statement
Coordinated or automated accounts can each look ordinary. Looking at **relationships and timing between accounts** reveals what per-account checks miss.

## 3. Business objectives
Which accounts are suspicious? Which groups act together? Which communities concentrate risk? Why was an account flagged? Which should a reviewer open first?

## 4. Why graph analytics?
Coordination is a property of pairs and groups (shared targets, synchronised timing, overlapping neighbourhoods). Graph structure turns that into measurable features and visual evidence.
This project uses **graph analytics + graph-derived features in classical ML**. It is *not* a graph neural network.

## 5. Dataset
Seeded, reproducible, fully fictional: `users, follows, interactions, posts, campaigns, ground_truth_groups` (90 days). Five populations with overlapping distributions plus deliberate look-alikes
(new genuine users, influencers, power users, tight friend circles). Ground truth is used only for the supervised target and for retrospective evaluation. See `docs/data_dictionary.md`.
Presets: `dev` (1,000 accounts) and `full` (9,000 accounts); every size is overridable. `data/sample/` holds the dev dataset (seed 42).

## 6-11. Method (details in `docs/methodology.md`)
* **Graphs:** follow (DiGraph), interaction (weighted DiGraph), social (undirected), coordination.
* **Features:** 42 behaviour / temporal / graph features; leakage guard `assert_no_leakage`.
* **Communities:** Louvain; review priority = enrichment of flagged/coordinated accounts vs platform base rate (density alone never counts).
* **Coordination:** shared-target Jaccard + 1/5/15-minute synchronisation + repeated posts + neighbourhood overlap -> documented, configurable pair score; groups explained automatically.
* **Models:** Isolation Forest; Random Forest tabular baseline vs graph-enhanced on the same held-out accounts + repeated splits; class weights (no SMOTE); out-of-fold scoring.
* **Risk score (0-100):** `0.35 supervised + 0.20 anomaly + 0.25 coordination + 0.10 community + 0.10 behaviour`; levels Low/Moderate/Elevated/High/Critical = <30 / 30 / 50 / 70 / 85 (configurable).

## 12-14. Application
Premium dark "security analytics" UI with 8 pages: Network Overview, Account Risk Detection, Community Intelligence, **Network Explorer**, Behaviour Analysis, Model Performance, Investigation Reports, About.
The Network Explorer shows a capped 1- or 2-hop neighbourhood around one account (nodes coloured by risk, edges typed follow / interaction / coordination), with filters by risk, community and edge type.
Select an account in the sidebar or click a node to re-centre; the investigation panel shows profile, network, behaviour, coordination evidence, reasons, component breakdown and suggested actions.
The dashboard only **reads** saved results - it never retrains.

## Results (reference run, seed 42 - re-run to see yours)
These numbers come from actually executing the pipeline; they are synthetic-data results.

| | dev (1,000 accounts) | full (9,000 accounts) |
|---|---|---|
| Graph-enhanced RF PR-AUC (single held-out split) | 0.932 | 0.884 |
| Tabular baseline RF PR-AUC | 0.944 | 0.847 |
| Repeated splits, PR-AUC mean +/- std (graph vs baseline) | see `reports/model_evaluation.md` | 0.906 +/- 0.036 vs 0.859 +/- 0.022 |
| Isolation Forest (unsupervised) ROC-AUC on test accounts | see report | 0.851 |
| Planted groups recovered by coordination engine | 6 of 6 | 14 of 15 |
| Coordination group purity (share of members that are suspicious) | 60% | 56% |

On the full dataset graph features helped modestly; on the small dev set the baseline was marginally better. **Graph features are not guaranteed to help.**
Friend circles look coordinated and lower group purity - this is intentional and is discussed in the generated `reports/business_insights.md`. No account reached the Critical level (>= 85) in the full run; the thresholds are configurable.
Full pipeline time on a 1-vCPU Linux sandbox: ~3 minutes, peak memory ~0.5 GB; dev: under 1 minute.

## 15. Limitations
Synthetic data with cleaner planted patterns than reality; few positives -> noisy metrics; thresholds tuned on synthetic data; features use a retrospective 90-day window (no temporal split);
friend circles cause false coordination groups; models are not calibrated probabilities.

## 16. Ethical considerations
See `docs/ethical_considerations.md`: decision support only, human review mandatory, no automatic bans, false-positive harm, privacy, fairness, adaptive adversaries.

## 17. Future improvements
Temporal train/test split, probability calibration, SHAP, semi-supervised labelling, content signals, graph neural networks (GraphSAGE), adversarial testing, incremental updates.

---

# Installation and run guide (macOS, Apple Silicon M1/M2/M3)

Everything below is free. No Docker, cloud, API key, credit card or organisation e-mail is needed. Lines beginning with `$` are typed in **Terminal**
(press `Cmd + Space`, type `Terminal`, press Enter). Do not type the `$`.

## Step 1 - Check what you already have
```bash
$ sw_vers                    # macOS version (12+ recommended)
$ uname -m                   # should print: arm64   (Apple Silicon)
$ python3 --version          # Python 3.11, 3.12 or 3.13 is fine
$ git --version
$ brew --version             # Homebrew; "command not found" is OK - install it in Step 2
$ df -h /                    # free disk space; you need ~3 GB free
```
If `uname -m` prints `x86_64`, your Terminal is running under Rosetta - open a normal Terminal, not a Rosetta one.

## Step 2 - Install the tools you are missing
1. **Command Line Tools** (gives `git`): `xcode-select --install` and click Install.
2. **Homebrew** (free package manager) - follow the one-line installer at https://brew.sh, then make it available in your shell:
   ```bash
   $ echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
   $ eval "$(/opt/homebrew/bin/brew shellenv)"
   ```
3. **Python 3.12 and Git:** `brew install python@3.12 git`  (check with `python3.12 --version`)
4. **VS Code (free editor):** `brew install --cask visual-studio-code`  (or download from https://code.visualstudio.com)
   In VS Code install the extensions *Python* and *Jupyter* (Extensions icon on the left).

## Step 3 - Get the project and open it
Unzip `trustgraph-fraud-detection.zip` (double-click it), then:
```bash
$ cd ~/Downloads/trustgraph-fraud-detection      # adjust if you unzipped elsewhere
$ code .                                           # opens the folder in VS Code (VS Code: Cmd+Shift+P -> "Shell Command: Install 'code' command" if needed)
```

## Step 4 - Create and activate a virtual environment (an isolated Python for this project)
```bash
$ python3.12 -m venv .venv
$ source .venv/bin/activate          # your prompt now starts with (.venv)
$ python -m pip install --upgrade pip
$ pip install -r requirements.txt    # 3-8 minutes; downloads ready-made arm64 wheels, nothing is compiled
```
Reactivate later with `source .venv/bin/activate` (from the project folder). In VS Code choose the interpreter: `Cmd+Shift+P` -> *Python: Select Interpreter* -> `.venv`.

## Step 5 - Verify the install (optional but recommended)
```bash
$ pytest                             # 34 tests, about 1-2 minutes; all should pass
```

## Step 6 - Generate data, run the whole analysis (ONE command)
```bash
$ python scripts/run_pipeline.py --size dev      # ~1,000 accounts, under a minute - start here
$ python scripts/run_pipeline.py --size full     # ~9,000 accounts, a few minutes
```
It runs 12 steps: generate data -> validate -> graphs -> communities -> coordination -> features -> Isolation Forest -> model comparison -> risk scores -> community analysis -> save -> reports.
Useful options: `--seed 7`, `--output-dir ~/trustgraph_out`, `--n-users 3000`, `--tune` (grid search), `--skip-generation` (reuse existing CSVs).
Only generate data: `python -m data_generation.generate_dataset --size dev`.
Outputs: `data/raw`, `data/processed`, `models/saved`, `reports/` (open the `.md` files in VS Code with `Cmd+Shift+V` for a preview).
If you used `--output-dir`, start the app with `TRUSTGRAPH_OUTPUT=~/trustgraph_out streamlit run app.py`.

## Step 7 - Launch the dashboard
```bash
$ streamlit run app.py
```
Your browser opens http://localhost:8501. Use the left sidebar to move between the 8 pages. **Stop the server:** click the Terminal and press `Ctrl + C`. Leave the virtual environment with `deactivate`.

## Step 8 - Explore the notebook (optional)
Open `notebooks/exploratory_graph_analysis.ipynb` in VS Code, pick the `.venv` kernel, run all cells (after Step 6).

## Step 9 - Put it on GitHub (free)
1. Create a free account at https://github.com (a personal e-mail is fine) and a **new empty repository** named `trustgraph-fraud-detection` (do not add a README there).
2. In Terminal, inside the project folder:
   ```bash
   $ git init
   $ git config user.name "Your Name"
   $ git config user.email "your-github-email@example.com"
   $ git add .
   $ git commit -m "TrustGraph: graph ML fake-account and coordinated-behaviour detection"
   $ git branch -M main
   $ git remote add origin https://github.com/<your-username>/trustgraph-fraud-detection.git
   $ git push -u origin main
   ```
   GitHub does not accept your account password in Terminal. Easiest: `brew install gh` then `gh auth login` (choose HTTPS, login with browser), and run `git push -u origin main` again.
3. `.gitignore` already excludes the virtual environment, caches, generated CSVs and model files; `data/sample/` (small) is included. Add **real screenshots** to `screenshots/` (see its README) and reference them here.

## Troubleshooting
| Problem | Fix |
|---|---|
| `zsh: command not found: brew` | Run the two `shellenv` lines in Step 2.2, then reopen Terminal |
| `python3.12: command not found` | `brew install python@3.12` (or use `python3` if it is 3.11-3.13) |
| `pip install` fails to build a package | Update pip (`python -m pip install --upgrade pip`) and make sure you use Python 3.11-3.13 (very new versions may lack wheels) |
| `ModuleNotFoundError` | The venv is not active: run `source .venv/bin/activate` in the project folder |
| App says "No results found yet" | Run `python scripts/run_pipeline.py --size dev` first (and use the same `--output-dir` for both commands) |
| Port 8501 already in use | `streamlit run app.py --server.port 8502` |
| Browser did not open | Open http://localhost:8501 manually |
| Slow or fan noise on full data | Use `--size dev`, or `--n-users 3000`; close other apps |
| Network Explorer click does nothing | Use the account selector in the sidebar (click support needs Streamlit >= 1.35) |
| Tests fail after editing `config.py` | Thresholds are asserted in a few tests; revert or update the tests |

## Project map
```
app.py  config.py  requirements.txt  pytest.ini
data_generation/  graph/  features/  analysis/  models/  visualization/  pages/
scripts/run_pipeline.py     notebooks/     tests/     docs/     reports/     data/{raw,processed,sample}
```
Deep dives: `docs/architecture.md`, `docs/methodology.md`, `docs/data_dictionary.md`, `docs/model_documentation.md`, `docs/ethical_considerations.md`, `docs/interview_preparation.md`.
