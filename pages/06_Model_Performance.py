import pandas as pd
import streamlit as st

from visualization import dashboard_charts as ch, data_access, theme as ui

ui.header("Model Performance", "Isolation Forest, tabular baseline and graph-enhanced Random Forest on the same held-out accounts")
ctx = data_access.context()
ev = ctx["eval"]
models = ev["models"]
ui.note("All numbers come from the pipeline run on <b>synthetic data</b>. They are not production fraud-detection accuracy.", warn=True)
g, b = models["Graph-enhanced"], models["Tabular baseline (no graph)"]
st.caption(f"Held-out test set: {g['n_test']:,} accounts, of which {g['n_positive']} are synthetic suspicious. Thresholds were chosen on training data only.")

rows = [{"model": k, **{m: v[m] for m in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}} for k, v in models.items()]
ui.table(pd.DataFrame(rows).round(3), hide_index=True)
a, c = st.columns(2)
with a:
    ui.plot(ch.metric_bars(models), key="m1")
with c:
    ui.plot(ch.curves(models, "pr"), key="m2")
a, c = st.columns(2)
with a:
    ui.plot(ch.curves(models, "roc"), key="m3")
with c:
    pick = st.selectbox("Confusion matrix for", list(models))
    ui.plot(ch.confusion_heatmap(models[pick]["confusion_matrix"], f"{pick} (threshold {models[pick]['threshold']:.2f})"), key="m4")

st.subheader("Does graph information help?")
rep = pd.DataFrame(ev["repeated"])
ui.table(rep.round(3), hide_index=True)
gr, br = rep[rep.model.str.startswith("Graph")].iloc[0], rep[rep.model.str.startswith("Tabular")].iloc[0]
diff = gr.pr_auc_mean - br.pr_auc_mean
noise = max(gr.pr_auc_std, br.pr_auc_std)
verdict = ("Graph features gave a clear improvement" if diff > 2 * noise else "Graph features gave a small, statistically unclear difference" if abs(diff) <= 2 * noise
           else "The tabular baseline was better")
ui.note(f"<b>{verdict}</b> on this synthetic data: mean PR-AUC {gr.pr_auc_mean:.3f} (graph-enhanced) vs {br.pr_auc_mean:.3f} (baseline) over repeated splits, "
        f"split-to-split std about {noise:.3f}. Behavioural features already separate most suspicious accounts here; graph features matter most for accounts "
        "that look ordinary on their own. There is no guarantee graph features help on other data.")
st.subheader("Errors in plain language")
st.markdown(f"- **False positives** (genuine accounts flagged): {g['confusion_matrix'][0][1]} for the graph-enhanced model - each wastes reviewer time.\n"
            f"- **False negatives** (suspicious accounts missed): {g['confusion_matrix'][1][0]} - harm continues undetected.\n"
            "- **Precision** = of the accounts flagged, how many were really suspicious. **Recall** = of all suspicious accounts, how many were caught. "
            "In fraud work you usually trade one against the other by moving the threshold.")
imp = pd.DataFrame(ev["importance"]["Graph-enhanced"])
ui.plot(ch.importance_bar(imp), key="m5")
st.caption("Importance is global. It shows which features the model relies on overall, not why one account was flagged.")
