"""Streamlit UI for the research agent:  streamlit run ui.py

Pages in the sidebar: Researcher (chat), Agents (background agents), Nightly Lab (sandboxed CPU nanoGPT A/B
architecture experiments), Review (spaced repetition), and Dashboard (local log dashboard).
"""
import streamlit as st

from app_pages.shared import theme_toggle

st.set_page_config(page_title="ML Researcher", page_icon="🔬", layout="wide")

# The sidebar's own collapse button («) normally shows only while the mouse is over the sidebar header;
# keep it visible. Once collapsed, Streamlit's expand button (») at the top left opens it again.
st.html("""<style>
[data-testid="stSidebarCollapseButton"] { display: inline-flex !important; visibility: visible !important;
                                          opacity: 1 !important; }
</style>""")

theme_toggle()

st.navigation([
    st.Page("app_pages/researcher.py", title="Researcher", icon="🔬", default=True),
    st.Page("app_pages/agents.py", title="Agents", icon="🤖"),
    st.Page("app_pages/lab.py", title="Nightly Lab", icon="🧪"),
    st.Page("app_pages/review.py", title="Review", icon="🔁"),
    st.Page("app_pages/dashboard.py", title="Dashboard", icon="📈"),
]).run()
