"""TRUSTGRAPH - Graph Intelligence for Detecting Suspicious Accounts and Coordinated Behaviour.

Launch:  streamlit run app.py
The dashboard only READS results saved by `python scripts/run_pipeline.py`; it never retrains models.
"""
import streamlit as st

st.set_page_config(page_title="TrustGraph", page_icon="🕸️", layout="wide", initial_sidebar_state="expanded")

from visualization import theme as ui  # noqa: E402

ui.inject_css()
pages = [
    st.Page("pages/01_Network_Overview.py", title="Network Overview", icon="🌐", default=True),
    st.Page("pages/02_Account_Risk_Detection.py", title="Account Risk Detection", icon="🚨"),
    st.Page("pages/03_Community_Intelligence.py", title="Community Intelligence", icon="🧩"),
    st.Page("pages/04_Network_Explorer.py", title="Network Explorer", icon="🕸️"),
    st.Page("pages/05_Behaviour_Analysis.py", title="Behaviour Analysis", icon="📈"),
    st.Page("pages/06_Model_Performance.py", title="Model Performance", icon="🎯"),
    st.Page("pages/07_Investigation_Reports.py", title="Investigation Reports", icon="📝"),
    st.Page("pages/08_About_TrustGraph.py", title="About TrustGraph", icon="ℹ️"),
]
st.sidebar.markdown("<div class='tg-title' style='font-size:1.4rem'>TRUSTGRAPH</div>", unsafe_allow_html=True)
st.sidebar.caption("Synthetic-data simulation - human review required")
nav = st.navigation(pages)
st.markdown("<div class='tg-title'>TRUSTGRAPH</div><p class='tg-sub'>Graph Intelligence for Detecting Suspicious Accounts and Coordinated Behaviour.</p>",
            unsafe_allow_html=True)
nav.run()
