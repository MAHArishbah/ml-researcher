"""After the background loading, the loaded libraries are set aside from garbage collection, once, whatever failed."""
import ast
import contextlib
import gc
import threading
from pathlib import Path
from types import SimpleNamespace

PAGE = Path(__file__).resolve().parents[1] / "app_pages" / "researcher.py"


def test_libraries_are_set_aside_after_loading(monkeypatch):
    fn = next(n for n in ast.parse(PAGE.read_text(encoding="utf-8")).body
              if isinstance(n, ast.FunctionDef) and n.name == "load_libraries")
    fn.decorator_list = []                               # st.cache_resource: once per app process
    calls, done = [], threading.Event()

    class NoCredentials:
        @property
        def bound(self):
            calls.append("model")
            raise RuntimeError("no credentials")

    def load(name):
        calls.append("import")
        raise ImportError(name)

    fake_gc = SimpleNamespace(collect=lambda: calls.append("collect"),
                              freeze=lambda: (calls.append("freeze"), done.set()))
    model = NoCredentials()
    scope = {"threading": threading, "contextlib": contextlib, "gc": fake_gc,
             "remember_loaded_modules": lambda: calls.append("remember"),
             "importlib": SimpleNamespace(import_module=load),
             "llm": SimpleNamespace(FAST_LLM=model, MAIN_LLM=model, RESEARCH_LLM=model)}
    exec(compile(ast.Module([fn], []), str(PAGE), "exec"), scope)
    now = scope["load_libraries"]()
    now.set()
    assert done.wait(5)
    assert calls[-3:] == ["remember", "collect", "freeze"] and calls.count("freeze") == 1
    assert calls.count("model") == 3 and "import" in calls


def test_objects_made_later_are_still_collected():
    class Loop:
        pass
    gc.collect()
    gc.freeze()
    try:
        a = Loop()
        a.me = a
        del a
        assert gc.collect() >= 1
    finally:
        gc.unfreeze()
