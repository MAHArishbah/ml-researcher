"""Streamlit UI for Residual:  streamlit run ui.py

Pages in the sidebar: Researcher (chat), Digest (overnight ML shortlist), Agents (background agents),
Nightly Lab (sandboxed CPU A/B architecture experiments), Review (spaced repetition), and Dashboard (logs).
"""
import html
from pathlib import Path

import streamlit as st

from app_pages.login import render_sign_out_button, require_login
from app_pages.shared import page_tab_title, theme_toggle
from ml_researcher import pdfworker

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_DARK = ASSETS_DIR / "residual_logo.svg"
LOGO_LIGHT = ASSETS_DIR / "residual_logo_light.svg"
LOGO_ICON = ASSETS_DIR / "residual_icon.svg"

pdfworker.use()                              # every page reads PDFs outside this process

require_login()                              # blocks navigation, sidebar and data loading until signed in

pg = st.navigation([
    st.Page("app_pages/researcher.py", title="Researcher", icon="🔬", default=True),
    st.Page("app_pages/digest.py", title="Digest", icon="📰"),
    st.Page("app_pages/agents.py", title="Agents", icon="🤖"),
    st.Page("app_pages/lab.py", title="Nightly Lab", icon="🧪"),
    st.Page("app_pages/review.py", title="Review", icon="🔁"),
    st.Page("app_pages/dashboard.py", title="Dashboard", icon="📈"),
])

st.set_page_config(page_title=page_tab_title(pg.title), page_icon="🔬", layout="wide")

# The sidebar's own collapse button («) normally shows only while the mouse is over the sidebar header;
# keep it visible. Once collapsed, Streamlit's expand button (») at the top left opens it again.
st.html("""<style>
[data-testid="stSidebarCollapseButton"] { display: inline-flex !important; visibility: visible !important;
                                          opacity: 1 !important; }
</style>""")

mode = theme_toggle()
st.logo(str(LOGO_LIGHT if mode == "light" else LOGO_DARK), icon_image=str(LOGO_ICON), size="medium")
render_sign_out_button()

# Keep "Residual" visible in the main view on every page (both sidebar open and collapsed, light & dark themes).
st.html(
    '<div style="display:flex;align-items:center;gap:8px;padding:0 0 6px 0;margin-bottom:4px;'
    'border-bottom:1px solid rgba(128,128,128,0.22);font-family:system-ui,-apple-system,sans-serif;">'
    '<span style="display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;'
    'border-radius:5px;background:#4F46E5;color:#fff;font-size:12px;font-weight:700;">R</span>'
    '<span style="font-size:0.95rem;font-weight:700;letter-spacing:-0.01em;">Residual</span>'
    f'<span style="opacity:0.55;font-size:0.85rem;">· {html.escape(pg.title)}</span>'
    "</div>"
)

if pg.title == "Researcher":                 # once per app process, after the logo and sidebar are drawn
    import app_pages.first_load  # noqa: F401
pg.run()
