"""start.py must behave like `streamlit run ui.py`, with the first page's libraries loaded a little earlier."""
import json

import start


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
    assert asked == ["app_pages.first_load"]
