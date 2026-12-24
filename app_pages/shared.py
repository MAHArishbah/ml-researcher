"""Resources shared by the app's pages (one per app process, not per page): conversation store, graph & UI theme."""
import logging
import sqlite3
import threading

import streamlit as st

from ml_researcher.config import (
    CHECKPOINT_DB,
    DATA_DIR,
    SQLITE_TIMEOUT_S,
    concurrent_pragmas,
    private_dir,
    read_json,
    write_json,
)

PREFS_FILE = DATA_DIR / "ui_prefs.json"
VALID_THEMES = ("dark", "light")


@st.cache_resource
def backend():
    """One SQLite saver + compiled graph shared by all browser sessions and pages."""
    # ~5 s of imports: here, so ui.py can draw the logo and sidebar before they load
    from langgraph.checkpoint.sqlite import SqliteSaver

    from ml_researcher.graph import build_graph
    private_dir(CHECKPOINT_DB.parent)
    saver = SqliteSaver(concurrent_pragmas(sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False,
                                                           timeout=SQLITE_TIMEOUT_S)))
    saver.lock = threading.RLock()           # re-entrant: StoppableSaver holds it around super().put
    return saver, build_graph(checkpointer=saver)


def list_threads(saver) -> list:
    """Thread ids, most recently used first (checkpoint ids are time-ordered)."""
    try:
        with saver.lock:
            rows = saver.conn.execute("SELECT thread_id FROM checkpoints GROUP BY thread_id "
                                      "ORDER BY MAX(checkpoint_id) DESC").fetchall()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:        # table not created before the first message
        return []


def load_theme() -> str | None:
    """Saved theme preference ('dark' or 'light') from ~/.ml_researcher/ui_prefs.json, or None if unset."""
    val = str(read_json(PREFS_FILE).get("theme") or "").lower()
    return val if val in VALID_THEMES else None


def save_theme(theme: str) -> str:
    """Persist theme ('dark' or 'light') atomically in ~/.ml_researcher/ui_prefs.json."""
    if theme not in VALID_THEMES:
        raise ValueError(f"theme must be one of {VALID_THEMES}")
    prefs = read_json(PREFS_FILE)
    prefs["theme"] = theme
    write_json(PREFS_FILE, prefs)
    return theme


def current_theme() -> str:
    """Active theme ('dark' or 'light'): saved preference -> config/browser -> 'dark'. One app-wide setting:
    theme.base is process-wide in Streamlit, so a per-session copy would make two open tabs flip it back and forth."""
    ctx_theme = getattr(getattr(st, "context", None), "theme", None)
    for candidate in (
        load_theme(),
        st.get_option("theme.base"),
        getattr(ctx_theme, "type", None) if ctx_theme is not None else None,
    ):
        val = str(candidate or "").lower()
        if val in VALID_THEMES:
            return val
    return "dark"


_theme_switch_ok = True     # False once switching failed: the toggle then hides itself instead of erroring


def apply_theme(theme: str) -> bool:
    """Switch Streamlit's native theme.base ('dark' or 'light'). Returns True if the option changed.
    The public st.set_option refuses theme.* at runtime (Streamlit 1.66), so this uses the private
    st._config.set_option; if a Streamlit upgrade removes or changes it, theming is disabled, never the app."""
    global _theme_switch_ok
    if theme not in VALID_THEMES:
        raise ValueError(f"theme must be one of {VALID_THEMES}")
    try:
        if st.get_option("theme.base") == theme:
            return False
        st._config.set_option("theme.base", theme)
        return True
    except Exception as e:                      # private API gone/changed: keep the app working
        _theme_switch_ok = False
        logging.getLogger("ml_researcher.ui").warning("theme switching unavailable: %s", e)
        return False


def theme_toggle() -> str:
    """Apply the saved app-wide Dark/Light theme and render a one-click toggle in the sidebar. Every tab reads the
    same saved preference, so tabs never undo each other; a tab picks up a change on its next rerun."""
    mode = current_theme()
    changed = apply_theme(mode)
    if not _theme_switch_ok:
        return mode
    if changed and st.session_state.get("_theme_synced") != mode:   # repaint once with the new theme
        st.session_state._theme_synced = mode
        st.rerun()
    st.session_state._theme_synced = mode

    next_mode = "light" if mode == "dark" else "dark"
    label = "☀️ Light mode" if mode == "dark" else "🌙 Dark mode"
    with st.sidebar:
        if st.button(label, key="toggle_theme", type="tertiary",
                     help=f"Switch the app to {next_mode} mode"):
            save_theme(next_mode)
            apply_theme(next_mode)
            st.session_state._theme_synced = next_mode
            st.rerun()
    return mode


def page_tab_title(page_title: str) -> str:
    """Browser tab title: 'Residual' on Researcher, 'Residual · <Page>' on other pages."""
    return "Residual" if page_title == "Researcher" else f"Residual · {page_title}"
