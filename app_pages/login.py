"""Login gate and sign-out control for Residual's Streamlit UI.

Enforced at the top of `ui.py` (before navigation or any page loads) and at the top of every page in
`app_pages/` so direct page execution can never bypass authentication.
"""
from __future__ import annotations

import contextlib

import streamlit as st

from ml_researcher import auth

_AUTH_KEY = "_residual_auth_fp"


def _bound_address() -> str:
    try:
        return str(st.get_option("server.address") or "localhost")
    except Exception:
        return "localhost"


def is_authenticated() -> bool:
    """True when this browser-tab session has verified the currently configured password hash."""
    fp = auth.hash_fingerprint()
    return bool(fp) and st.session_state.get(_AUTH_KEY) == fp


def sign_out() -> None:
    st.session_state.pop(_AUTH_KEY, None)


def render_sign_out_button() -> None:
    """Show a Sign out button in the sidebar whenever login is active for this session."""
    if auth.auth_state(_bound_address()) == "required" and is_authenticated():
        with st.sidebar:
            if st.button("🔒 Sign out", key="_residual_sign_out", use_container_width=True):
                sign_out()
                st.rerun()


def require_login() -> bool:
    """Gate the current Streamlit script run.

    - Returns True when access is allowed (either auth is disabled on localhost, or the tab is signed in).
    - Renders the branded login / setup screen and calls `st.stop()` otherwise.
    """
    addr = _bound_address()
    state = auth.auth_state(addr)
    if state == "disabled":
        return True
    if state == "required" and is_authenticated():
        return True

    with contextlib.suppress(Exception):
        st.set_page_config(page_title="Residual · Sign in", page_icon="🔬", layout="centered")

    st.html(
        '<div style="max-width:420px;margin:4rem auto 1.25rem auto;display:flex;align-items:center;gap:10px;'
        'font-family:system-ui,-apple-system,sans-serif;">'
        '<span style="display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;'
        'border-radius:8px;background:#4F46E5;color:#fff;font-size:16px;font-weight:700;">R</span>'
        '<span style="font-size:1.35rem;font-weight:700;letter-spacing:-0.01em;">Residual</span>'
        "</div>"
    )

    _, center, _ = st.columns([1.2, 1.6, 1.2])
    with center:
        if state == "misconfigured":
            if auth.configured_hash():
                st.error(
                    "**Login is misconfigured:** `APP_PASSWORD_HASH` in `.env` is not a valid scrypt hash."
                )
            else:
                st.error(
                    f"**Refused unauthenticated network access** (`server.address = {addr}`).\n\n"
                    "Set `APP_PASSWORD_HASH` in `.env` before opening Residual beyond `localhost`."
                )
            st.code("python -m ml_researcher.auth set-password", language="bash")
            st.caption("Generate a hash with the command above, add it to `.env`, and restart Residual.")
            st.stop()

        st.subheader("Sign in")
        rem = auth.check_lockout()
        if rem > 0:
            st.error(f"Too many failed attempts. Try again in {rem} seconds.")
            st.stop()

        with st.form("residual_login_form", clear_on_submit=True):
            password = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)

        if submitted:
            ok, msg = auth.authenticate(password)
            if ok:
                st.session_state[_AUTH_KEY] = auth.hash_fingerprint()
                st.rerun()
            else:
                st.error(msg)

        st.caption("Session stays unlocked for this browser tab until you click Sign out or refresh.")
    st.stop()
