"""The remembered module check must watch exactly what Streamlit's own check watches."""
import importlib
import sys
import types

import pytest
from streamlit.watcher import local_sources_watcher as watcher

from app_pages import module_check


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    """Streamlit's own function, put back after each test."""
    look_up = getattr(watcher.get_module_paths, "original", watcher.get_module_paths)
    monkeypatch.setattr(watcher, "get_module_paths", look_up)
    module_check._known.clear()
    return look_up


def test_same_files_for_every_loaded_module(plain):
    assert module_check.remember_loaded_modules()
    modules = {n: m for n, m in list(sys.modules.items()) if isinstance(m, types.ModuleType)}
    assert len(modules) > 500
    assert {n: watcher.get_module_paths(m) for n, m in modules.items()} == {n: plain(m) for n, m in modules.items()}


def test_an_edited_module_is_still_noticed(tmp_path, monkeypatch):
    """Through Streamlit's real watcher: a file change reaches the session, and the reloaded module is watched again."""
    monkeypatch.syspath_prepend(str(tmp_path))
    file, main = tmp_path / "edited_module_x.py", tmp_path / "main.py"
    file.write_text("A = 1\n")
    main.write_text("")
    old = importlib.import_module("edited_module_x")
    module_check.remember_loaded_modules()
    monkeypatch.setattr(watcher, "PathWatcher", lambda path, changed, **kw: types.SimpleNamespace(close=lambda: None))
    pages = types.SimpleNamespace(main_script_path=str(main), get_pages=dict)
    w, seen = watcher.LocalSourcesWatcher(pages), []
    w.register_file_change_callback(seen.append)
    try:
        w.update_watched_modules()
        assert w._watched_modules[str(file.resolve())].module_name == "edited_module_x"
        file.write_text("A = 22\n")
        w._pending_evictions.clear()
        # only this module: evicting the test run's other modules would upset later tests
        w._watched_modules = {k: v for k, v in w._watched_modules.items() if k == str(file.resolve())}
        w.on_path_changed(str(file))
        w.on_script_run()
        assert seen == [str(file)] and "edited_module_x" not in sys.modules
        importlib.invalidate_caches()
        new = importlib.import_module("edited_module_x")
        assert new is not old and new.A == 22
        assert watcher.get_module_paths(new) == {str(file.resolve())}
    finally:
        sys.modules.pop("edited_module_x", None)


def test_unfinished_and_namespace_modules_are_looked_up_every_time(tmp_path, plain):
    loading = types.ModuleType("loading_x")
    loading.__spec__ = types.SimpleNamespace(_initializing=True, origin=None)
    module_check.remember_loaded_modules()
    assert watcher.get_module_paths(loading) == set()
    loading.__file__ = str(tmp_path)                                   # known only later
    assert watcher.get_module_paths(loading) == plain(loading) == {str(tmp_path.resolve())}


def test_streamlit_without_the_function_keeps_its_own_check(monkeypatch):
    monkeypatch.delattr(watcher, "get_module_paths")
    assert module_check.remember_loaded_modules() is False
