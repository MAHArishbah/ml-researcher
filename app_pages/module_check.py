"""A cheaper version of Streamlit's check for code edits.

After a click, Streamlit looks up the file of every loaded module (over 2,000) if any new module was loaded since the
last check, so that it can watch your own files for edits. Files of modules it has already looked up don't move, so
this remembers them. What is watched, and how edits are noticed, stays the same.
"""
import logging
import sys
import threading
import weakref
from types import ModuleType

_known = weakref.WeakKeyDictionary()         # module -> its files; a module that is reloaded after an edit is a new key
_lock = threading.Lock()


def _settled(module) -> bool:
    """A normal, fully loaded module. Namespace packages can gain folders later, so they are looked up every time."""
    return (type(module) is ModuleType and isinstance(getattr(module, "__path__", []), list)
            and not getattr(getattr(module, "__spec__", None), "_initializing", False))


def _remembering(original):
    """Streamlit's function, asked only once for each module."""
    def look_up(module):
        if not _settled(module):
            return original(module)
        with _lock:
            paths = _known.get(module)
        if paths is None:
            paths = original(module)         # never hold _lock while looking up files on disk
            with _lock:
                _known[module] = paths
        return paths
    look_up.original = original
    return look_up


def remember_loaded_modules() -> bool:
    """Look up every module loaded so far now, instead of in the next click. Uses a private function of Streamlit
    (1.66): if an upgrade removes it, Streamlit's own check simply runs as before and this returns False."""
    try:
        from streamlit.watcher import local_sources_watcher as watcher
        with _lock:                          # two sessions can start at the same time: only one may wrap it
            look_up = watcher.get_module_paths
            if not hasattr(look_up, "original"):
                look_up = watcher.get_module_paths = _remembering(look_up)
        for module in list(sys.modules.values()):
            look_up(module)
        return True
    except Exception as e:                   # never the reason the app doesn't work
        logging.getLogger("ml_researcher.ui").warning("module check not sped up: %s", e)
        return False
