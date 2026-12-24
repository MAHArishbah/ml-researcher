"""start.py must behave like `streamlit run ui.py`, with the first page's libraries loaded a little earlier."""
import ast
import json
from pathlib import Path

import start

ROOT = Path(__file__).resolve().parents[1]


def test_loads_what_the_page_imports_in_the_same_order():
    """In another order, the page and the background loading could each wait for a module the other is loading."""
    names = ["app_pages.shared"]                                       # ui.py's own import
    for node in ast.parse((ROOT / "app_pages" / "researcher.py").read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module == "ml_researcher":
            names += [f"ml_researcher.{a.name}" for a in node.names]
        elif node.module.split(".")[0] in ("ml_researcher", "app_pages", "langchain_core", "langgraph"):
            names.append(node.module)
    ours = [n for n in start.FIRST_PAGE if n != "ml_researcher.graph"]                      # backend() loads it last
    assert ours == [n for n in dict.fromkeys(names) if n != "app_pages.module_check"]
    assert start.FIRST_PAGE[-1] == "ml_researcher.graph"


def test_saved_theme_is_used_from_the_start(tmp_path, monkeypatch):
    from ml_researcher import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert start.options(["--server.port", "1"]) == ["--server.port", "1"]                  # nothing saved
    (tmp_path / "ui_prefs.json").write_text(json.dumps({"theme": "light"}))
    assert start.options(["--server.port", "1"]) == ["--theme.base", "light", "--server.port", "1"]
    assert start.options(["--theme.base=dark"]) == ["--theme.base=dark"]                    # the user's choice wins
    (tmp_path / "ui_prefs.json").write_text(json.dumps({"theme": "pink; rm"}))
    assert start.options([]) == []


def test_a_broken_library_does_not_stop_the_app(monkeypatch):
    asked = []

    def broken(name):
        asked.append(name)
        raise ImportError(name)
    monkeypatch.setattr(start, "wait_for_server", lambda: None)
    monkeypatch.setattr(start.importlib, "import_module", broken)
    start.load_first_page()
    assert set(start.FIRST_PAGE) <= set(asked)
