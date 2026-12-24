"""Load the Researcher page's libraries, once per app process, with garbage collection paused.

Loading creates several hundred thousand objects that all stay until the app closes. Python would search them for
garbage again and again while they load, and Streamlit searches everything once more after every click. So: pause while
loading, then set the loaded objects aside (gc.freeze), so later searches only look at what came afterwards."""
import gc

gc.disable()
try:
    import langgraph.checkpoint.sqlite  # noqa: F401

    import ml_researcher.graph
    import ml_researcher.runner  # noqa: F401
finally:
    gc.enable()
gc.freeze()
