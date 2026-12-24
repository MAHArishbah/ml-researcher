"""Start the web UI:  python start.py [Streamlit options]

The same as `streamlit run ui.py`, but the app's libraries load while the browser is still opening the page. With
`streamlit run`, nothing happens in that time: Streamlit reads ui.py only once the browser has connected.
"""
import contextlib
import http.client
import importlib
import sys
import threading
import time
from pathlib import Path

UI = Path(__file__).resolve().with_name("ui.py")
# What the first page imports, in the page's own order (tests/test_start.py compares them): the page then waits for
# whatever is still loading here instead of loading something else at the same time.
FIRST_PAGE = ("app_pages.shared", "langchain_core.messages", "langgraph.checkpoint.sqlite",
              *(f"ml_researcher.{m}" for m in (
                  "attachments", "audit", "conversations", "export", "llm", "memory", "readers", "sources", "stt",
                  "study", "tools", "vectordb", "config", "guards", "logging_config", "render", "runner", "vision",
                  "graph")))


def wait_for_server(seconds: float = 15):
    """Until the server answers, which is after it has asked the browser to open: loading earlier would delay both."""
    from streamlit import config as st_config
    from streamlit import runtime
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(0.02)
        if runtime.exists():
            conn = http.client.HTTPConnection("127.0.0.1", st_config.get_option("server.port"), timeout=seconds)
            with contextlib.suppress(ConnectionRefusedError):        # not listening yet
                conn.request("GET", "/_stcore/health")
                conn.getresponse()
                return


def load_first_page():
    wait_for_server()
    for name in FIRST_PAGE:
        with contextlib.suppress(Exception):     # the page imports it again and shows what is wrong
            importlib.import_module(name)


def options(args: list[str]) -> list[str]:
    """Start with the saved Dark/Light theme. Otherwise the first page is drawn twice: once to notice the theme."""
    from ml_researcher.config import DATA_DIR, read_json
    theme = str(read_json(DATA_DIR / "ui_prefs.json").get("theme") or "").lower()
    if theme not in ("dark", "light") or any(a.startswith("--theme.base") for a in args):
        return args
    return ["--theme.base", theme, *args]


if __name__ == "__main__":
    from streamlit.web.cli import main
    sys.argv = ["streamlit", "run", str(UI), *options(sys.argv[1:])]
    threading.Thread(target=load_first_page, daemon=True).start()
    main()
