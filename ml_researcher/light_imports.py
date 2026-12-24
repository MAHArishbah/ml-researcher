"""Leave out large library parts that the app never uses.

LangGraph needs one small class from langgraph_sdk, and LangSmith one type from langsmith.types. But importing anything
from a package first runs the package's own __init__, and these two load about 260 more modules: a client for
LangGraph's hosted server, and every type of LangSmith's web API.

skip_init(name) puts such a package in place without running its __init__. When something does ask the package itself
for a name (`from langgraph_sdk import get_client`), the __init__ runs then, once, and it is an ordinary package."""
import contextlib
import importlib.util
import sys
import threading
import types

_lock = threading.RLock()                    # one for all, like the standard library's LazyLoader has one per module
_running = set()


class _NotRun(types.ModuleType):
    def __getattr__(self, attr: str):        # only called for a name the package doesn't have
        with _lock:                          # another thread waits here until the __init__ has finished
            if type(self) is _NotRun and self.__name__ not in _running:
                _running.add(self.__name__)
                try:
                    self.__spec__.loader.exec_module(self)
                    self.__class__ = types.ModuleType
                finally:
                    _running.discard(self.__name__)
        return types.ModuleType.__getattribute__(self, attr)


def skip_init(name: str) -> None:
    if name in sys.modules:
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
