"""Import a heavy library on first use instead of at app start.

    pymupdf = lazy("pymupdf")        # nothing is imported yet
    pymupdf.open(path)               # imported here, once, then an ordinary module

Python's import lock makes the first use safe from several threads. Reading, setting and deleting attributes all go
to the real module, so patching it in tests works as before."""
import importlib


class LazyModule:
    __slots__ = ("_lazy_name",)              # no __dict__ of its own: pytest's monkeypatch must see the module's

    def __init__(self, name: str):
        object.__setattr__(self, "_lazy_name", name)

    def __getattr__(self, attr: str):
        return getattr(importlib.import_module(object.__getattribute__(self, "_lazy_name")), attr)

    def __setattr__(self, attr: str, value) -> None:
        setattr(importlib.import_module(self._lazy_name), attr, value)

    def __delattr__(self, attr: str) -> None:
        delattr(importlib.import_module(self._lazy_name), attr)

    def __repr__(self) -> str:
        return f"<lazy module {self._lazy_name!r}>"


def lazy(name: str) -> LazyModule:
    return LazyModule(name)
