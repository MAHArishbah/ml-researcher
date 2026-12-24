"""Leave out large library parts that the app never uses.

LangGraph needs one small class from langgraph_sdk, and LangSmith one type from langsmith.types. But importing anything
from a package first runs the package's own __init__, and these two load about 260 more modules: a client for
LangGraph's hosted server, and every type of LangSmith's web API.

skip_init(name) puts such a package in place without running its __init__. When something does ask the package itself
for a name (`from langgraph_sdk import get_client`), the __init__ runs then, once, and it is an ordinary package."""
import contextlib
import importlib._bootstrap
import importlib.util
import sys
import threading
import types

_lock = threading.RLock()                    # one for all: one __init__ runs at a time
_running = set()
_ModuleLock = getattr(importlib._bootstrap, "_ModuleLock", None)
_init = _ModuleLock and _ModuleLock(__name__)            # only to ask Python whether the thread running it waits for us


def _wait_for_lock() -> bool:
    """False if waiting would never end: the thread that has the lock is itself waiting for a module that this thread
    is importing. The import system finds that out for its own locks; has_deadlock() is that check."""
    while not _lock.acquire(timeout=0.02):
        if _init.has_deadlock():
            return False
    return True


class _NotRun(types.ModuleType):
    def __getattr__(self, attr: str):        # only called for a name the package doesn't have
        # Another thread waits here until the __init__ has finished. If it can't, it goes on with the names that are
        # there by now: with two threads importing each other's modules, Python's import does the same.
        if _wait_for_lock():
            try:
                if type(self) is _NotRun and self.__name__ not in _running:
                    before, _init.owner = _init.owner, threading.get_ident()
                    _running.add(self.__name__)
                    try:
                        self.__spec__.loader.exec_module(self)
                        self.__class__ = types.ModuleType
                    finally:
                        _running.discard(self.__name__)
                        _init.owner = before
            finally:
                _lock.release()
        return types.ModuleType.__getattribute__(self, attr)


def skip_init(name: str) -> None:
    if name in sys.modules or not hasattr(_init, "has_deadlock"):       # the latter: another Python version
        return
    with contextlib.suppress(Exception):     # not installed, or not what we expect: it is then imported as usual
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.submodule_search_locations or not hasattr(spec.loader, "exec_module"):
            return
        package = importlib.util.module_from_spec(spec)
        package.__class__ = _NotRun
        sys.modules[name] = package
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, package)
