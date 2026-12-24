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


def test_gc_freeze_waits_until_all_running_answers_finish():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)
           and n.name in ("running", "release", "load_libraries")}
    for fn in fns.values():
        fn.decorator_list = []

    calls, remembered_twice, done = [], threading.Event(), threading.Event()

    def remember():
        calls.append("remember")
        if calls.count("remember") == 2:
            remembered_twice.set()

    fake_gc = SimpleNamespace(collect=lambda: calls.append("collect"),
                              freeze=lambda: (calls.append("freeze"), done.set()))
    model = SimpleNamespace(bound=object())
    scope = {
        "threading": threading, "contextlib": contextlib, "gc": fake_gc,
        "remember_loaded_modules": remember,
        "importlib": SimpleNamespace(import_module=lambda name: None),
        "llm": SimpleNamespace(FAST_LLM=model, MAIN_LLM=model, RESEARCH_LLM=model),
    }
    exec(compile(ast.Module([fns["running"], fns["release"], fns["load_libraries"]], []), str(PAGE), "exec"), scope)

    reg = scope["running"]()
    scope["running"] = lambda: reg
    t1, t2 = object(), object()
    with reg["lock"]:
        reg["threads"]["conv-a"] = t1
        reg["threads"]["conv-b"] = t2
        reg["idle"].clear()

    now = scope["load_libraries"]()
    now.set()
    assert remembered_twice.wait(5)
    assert not done.wait(0.15) and "freeze" not in calls

    # Ending only one of the two active answers is not enough
    scope["release"]("conv-a", t1)
    assert not done.wait(0.15) and "freeze" not in calls

    # Ending the last active answer lets collect + freeze proceed immediately
    scope["release"]("conv-b", t2)
    assert done.wait(5)
    assert calls[-3:] == ["remember", "collect", "freeze"]

