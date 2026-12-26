"""Load the Researcher page's libraries, once per app process, with garbage collection paused.

ui.py imports this just before the page, start.py while the browser is still opening it. If both do, the page waits
here until the loading is done, so two threads never load the same libraries in different orders.

Loading creates several hundred thousand objects that all stay until the app closes. Python would search them for
garbage again and again while they load, and Streamlit searches everything once more after every click. So: pause while
loading, then set the loaded objects aside (gc.freeze), so later searches only look at what came afterwards."""
import gc
import importlib

# What the page imports, in its own order (tests/test_first_load.py compares them), and the graph that backend() builds
FIRST_PAGE = ("app_pages.shared", "langchain_core.messages", "langgraph.checkpoint.sqlite", "app_pages.login",
              *(f"ml_researcher.{m}" for m in (
                  "attachments", "audit", "conversations", "export", "llm", "memory", "readers", "sources", "stt",
                  "study", "tools", "vectordb", "config", "guards", "logging_config", "render", "runner", "vision",
                  "graph")))

gc.disable()
try:
    for _name in FIRST_PAGE:
        importlib.import_module(_name)
finally:
    gc.enable()
gc.freeze()
