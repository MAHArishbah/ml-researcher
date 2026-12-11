"""Streamlit UI for the research agent:  streamlit run ui.py

Three pages in the sidebar: Researcher (the chat, app_pages/researcher.py), Review (spaced repetition of the
briefs' Self-test questions, app_pages/review.py) and Dashboard (the local log dashboard, app_pages/dashboard.py).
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
    st.Page("app_pages/review.py", title="Review", icon="🔁"),
    st.Page("app_pages/dashboard.py", title="Dashboard", icon="📈"),
]).run()
