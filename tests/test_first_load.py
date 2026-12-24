"""Garbage collection is paused only while the first page's libraries load, and always switched on again."""
import ast
import gc
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_collection_is_on_again_and_libraries_are_set_aside(tmp_path):
    code = ("import gc; import app_pages.first_load; import sys; "
            "print(gc.isenabled(), gc.get_freeze_count() > 50_000, 'ml_researcher.graph' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180,
                          env={**os.environ, "LOG_DIR": str(tmp_path)})
    assert done.stdout.strip().splitlines()[-1] == "True True True", done.stderr[-2000:]


def test_collection_is_on_again_when_a_library_is_broken(monkeypatch):
    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.sqlite", None)          # importing it now fails
    source = (ROOT / "app_pages" / "first_load.py").read_text(encoding="utf-8")
    try:
        exec(compile(source, "first_load.py", "exec"), {})
    except ImportError:
        assert gc.isenabled()
    else:
        raise AssertionError("the import should have failed")


def test_loaded_after_the_sidebar_and_before_the_page():
    body = [ast.unparse(n) for n in ast.parse((ROOT / "ui.py").read_text(encoding="utf-8")).body]
    at = next(i for i, line in enumerate(body) if "first_load" in line)
    assert body[at + 1] == "pg.run()" and any("st.logo" in line for line in body[:at])


def test_loads_what_the_page_imports_in_the_same_order():
    names = ["app_pages.shared"]                                       # ui.py's own import
    for node in ast.parse((ROOT / "app_pages" / "researcher.py").read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module == "ml_researcher":
            names += [f"ml_researcher.{a.name}" for a in node.names]
        elif node.module.split(".")[0] in ("ml_researcher", "app_pages", "langchain_core", "langgraph"):
            names.append(node.module)
    source = ast.parse((ROOT / "app_pages" / "first_load.py").read_text(encoding="utf-8"))
    listed = next(n.value for n in source.body if isinstance(n, ast.Assign) and n.targets[0].id == "FIRST_PAGE")
    ours = eval(compile(ast.Expression(listed), "first_load.py", "eval"))
    assert ours[-1] == "ml_researcher.graph"                           # backend() loads it last
    assert [*ours[:-1]] == [n for n in dict.fromkeys(names) if n != "app_pages.module_check"]
