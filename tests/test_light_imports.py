"""Skipped library parts stay skipped while the app doesn't need them, and are the real thing as soon as it does."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIPPED = ("langgraph_sdk", "langsmith.types")


def _run(code: str, tmp_path) -> str:
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180,
                          env={**os.environ, "LOG_DIR": str(tmp_path), "LANGSMITH_TRACING": "false"})
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_a_whole_turn_never_needs_them(tmp_path):
    """If a library update starts using them this fails: nothing breaks, but the app starts slower again."""
    code = f"""
import sys
from ml_researcher.graph import build_graph
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
build_graph(InMemorySaver())
g = StateGraph(MessagesState)
g.add_node("answer", lambda s: {{"messages": [FakeListChatModel(responses=["fine"]).invoke(s["messages"])]}})
g.add_edge(START, "answer"); g.add_edge("answer", END)
g = g.compile(checkpointer=InMemorySaver())
seen = list(g.stream({{"messages": [HumanMessage("hi")]}}, {{"configurable": {{"thread_id": "t"}}}},
                     stream_mode=["updates", "messages"]))
assert seen
print([type(sys.modules[n]).__name__ for n in {SKIPPED!r}])"""
    assert _run(code, tmp_path) == "['_NotRun', '_NotRun']"


@pytest.mark.parametrize("package", SKIPPED)
def test_same_names_as_a_normal_import(package, tmp_path):
    ask = ("; m = importlib.import_module({0!r}); getattr(m, 'x', None); print(type(m).__name__, sorted((k, "
           "getattr(v, '__module__', ''), type(v).__name__) for k, v in vars(m).items() if k[:2] != '__'))")
    normal = _run("import importlib" + ask.format(package), tmp_path)
    skipped = _run(f"import importlib, sys, ml_researcher; assert type(sys.modules[{package!r}]).__name__ == '_NotRun'"
                   + ask.format(package), tmp_path)
    assert skipped == normal and normal.startswith("module") and len(normal) > 200


@pytest.fixture
def pkg(tmp_path, monkeypatch):
    """A made-up package 'pkg_skip': its __init__ counts its runs, is slow, and loads a submodule."""
    folder = tmp_path / "pkg_skip"
    folder.mkdir()
    (folder / "__init__.py").write_text("import builtins, time\nbuiltins.pkg_skip_runs.append(1)\ntime.sleep(0.2)\n"
                                        "from pkg_skip.part import thing\nlate = 1\n")
    (folder / "part.py").write_text("thing = object()\n")
    (folder / "small.py").write_text("small = 5\n")
    import builtins
    monkeypatch.setattr(builtins, "pkg_skip_runs", [], raising=False)
    monkeypatch.syspath_prepend(tmp_path)
    yield builtins.pkg_skip_runs
    for name in [n for n in sys.modules if n.split(".")[0] == "pkg_skip"]:
        del sys.modules[name]


def test_runs_once_when_first_used_also_from_several_threads(pkg):
    from concurrent.futures import ThreadPoolExecutor

    from ml_researcher.light_imports import skip_init
    skip_init("pkg_skip")
    from pkg_skip.small import small
    assert small == 5 and pkg == []                                  # a submodule alone doesn't run it

    def use(_):
        from pkg_skip import late, thing  # noqa: F401
        return thing
    with ThreadPoolExecutor(8) as ex:
        things = list(ex.map(use, range(8)))
    import pkg_skip
    assert pkg == [1] and len(set(map(id, things))) == 1 and things[0] is pkg_skip.part.thing
    assert type(pkg_skip) is type(sys)
    with pytest.raises(AttributeError, match="has no attribute 'nope'"):
        _ = pkg_skip.nope


def test_an_init_that_fails_is_reported_and_tried_again(pkg, tmp_path):
    from ml_researcher.light_imports import skip_init
    (tmp_path / "pkg_skip" / "part.py").write_text("raise ImportError('broken install')\n")
    skip_init("pkg_skip")
    for _ in range(2):
        with pytest.raises(ImportError, match="broken install"):
            from pkg_skip import thing  # noqa: F401
    assert pkg == [1, 1]


def test_missing_or_loaded_packages_are_left_alone():
    import json

    from ml_researcher.light_imports import skip_init
    skip_init("no_such_package_at_all")
    skip_init("json")
    assert "no_such_package_at_all" not in sys.modules and sys.modules["json"] is json and type(json) is type(sys)


@pytest.mark.parametrize("order", ["name first", "submodule first"])
def test_two_threads_that_need_each_other_do_not_lock_up(order, tmp_path):
    """One thread runs the package's __init__, which imports 'sub'. Another one is importing 'sub', which asks the
    package for a name. If 'name' is defined first, both work. Otherwise it is an import error, as in plain Python."""
    lines = ["name = 1", "from pkg_loop.sub import x"]
    (tmp_path / "pkg_loop").mkdir()
    lines = lines if order == "name first" else lines[::-1]
    (tmp_path / "pkg_loop" / "__init__.py").write_text(
        "import time\nstarted.set()\nin_sub.wait(20)\ntime.sleep(0.5)  # until 'sub' has asked\n" + "\n".join(lines))
    (tmp_path / "pkg_loop" / "sub.py").write_text("x = 1\nin_sub.set()\nstarted.wait(20)\nfrom pkg_loop import name\n")
    code = f"""
import builtins, os, sys, threading
sys.path.insert(0, {str(tmp_path)!r})
from ml_researcher.light_imports import skip_init
builtins.started, builtins.in_sub = threading.Event(), threading.Event()
skip_init("pkg_loop")
got = {{}}
def run(who, code):
    try:
        exec(code, names := {{}})
        got[who] = names["got"]
    except ImportError:
        got[who] = "ImportError"
threads = [threading.Thread(target=run, args=a, daemon=True) for a in (
    ("sub", "import pkg_loop.sub; got = pkg_loop.sub.name"), ("package", "from pkg_loop import name as got"))]
for t in threads:
    t.start()
for t in threads:
    t.join(15)
print("LOCKED UP" if any(t.is_alive() for t in threads) else sorted(got.items()), flush=True)
os._exit(0)"""
    want = 1 if order == "name first" else "ImportError"
    assert _run(code, tmp_path) == str([("package", want), ("sub", want)])
