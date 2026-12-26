"""Start the web UI:  python start.py [Streamlit options]

The same as `streamlit run ui.py`, but the app's libraries load while the browser is still opening the page. With
`streamlit run`, nothing happens in that time: Streamlit reads ui.py only once the browser has connected.
"""
import contextlib
import http.client
import importlib
import ssl
import sys
import threading
import time
from pathlib import Path

UI = Path(__file__).resolve().with_name("ui.py")


def ask_server(port: int, https: bool, seconds: float) -> None:
    """One request to this computer, never anywhere else. Its certificate is made for the name in the browser, not for
    127.0.0.1, and may be self-signed: only this request accepts it anyway, and it sends and uses nothing."""
    if https:
        anyone = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        anyone.check_hostname, anyone.verify_mode = False, ssl.CERT_NONE
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=seconds, context=anyone)
    else:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=seconds)
    with contextlib.closing(conn):
        conn.request("GET", "/_stcore/health")
        conn.getresponse()


def wait_for_server(seconds: float = 15):
    """Until the server answers, which is after it has asked the browser to open: loading earlier would delay both."""
    from streamlit import config as st_config
    from streamlit import runtime
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        if runtime.exists():
            with contextlib.suppress(OSError, http.client.HTTPException):       # not listening yet
                ask_server(st_config.get_option("server.port"), bool(st_config.get_option("server.sslCertFile")), left)
                return
        time.sleep(0.02)


def load_first_page():
    wait_for_server()
    with contextlib.suppress(Exception):         # the page imports it again and shows what is wrong
        importlib.import_module("app_pages.first_load")


def options(args: list[str]) -> list[str]:
    """Start with the saved Dark/Light theme. Otherwise the first page is drawn twice: once to notice the theme."""
    from ml_researcher.config import DATA_DIR, read_json
    theme = str(read_json(DATA_DIR / "ui_prefs.json").get("theme") or "").lower()
    if theme not in ("dark", "light") or any(a.startswith("--theme.base") for a in args):
        return args
    return ["--theme.base", theme, *args]


def _requested_address(args: list[str]) -> str:
    """Resolve the server address from CLI args or STREAMLIT_SERVER_ADDRESS (defaults to localhost)."""
    import os
    addr = os.getenv("STREAMLIT_SERVER_ADDRESS", "")
    for i, arg in enumerate(args):
        if arg.startswith("--server.address="):
            addr = arg.split("=", 1)[1]
        elif arg == "--server.address" and i + 1 < len(args):
            addr = args[i + 1]
    return addr or "localhost"


def check_network_auth(args: list[str]) -> None:
    """Refuse to bind beyond localhost unless a valid APP_PASSWORD_HASH is configured in .env."""
    from ml_researcher import auth
    addr = _requested_address(args)
    state = auth.auth_state(addr)
    if state == "misconfigured":
        if auth.configured_hash():
            msg = (
                "Error: APP_PASSWORD_HASH in .env is invalid. "
                "Regenerate it with: python -m ml_researcher.auth set-password"
            )
        else:
            msg = (
                f"Error: refusing to bind Residual to non-loopback address '{addr}' without login protection.\n"
                "Run `python -m ml_researcher.auth set-password`, add APP_PASSWORD_HASH to .env, and retry."
            )
        raise SystemExit(msg)


if __name__ == "__main__":
    from streamlit.web.cli import main
    check_network_auth(sys.argv[1:])
    sys.argv = ["streamlit", "run", str(UI), *options(sys.argv[1:])]
    threading.Thread(target=load_first_page, daemon=True).start()
    main()
