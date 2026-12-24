"""Heavy libraries load on first use, not when the app starts."""
import os
import subprocess
import sys
from pathlib import Path

from ml_researcher import lazy, llm

ROOT = Path(__file__).resolve().parent.parent
HEAVY = ("google.genai", "langchain_google_genai", "pymupdf", "docx", "pptx", "arxiv", "googleapiclient")


def test_building_the_graph_loads_no_heavy_library(tmp_path):
    code = ("import sys; from ml_researcher.graph import build_graph; from langgraph.checkpoint.memory import "
            f"InMemorySaver; build_graph(InMemorySaver()); print([m for m in {HEAVY!r} if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180,
                          env={**os.environ, "LOG_DIR": str(tmp_path)})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"


def test_lazy_module_is_the_module(monkeypatch):
    import json
    mod = lazy.lazy("json")
    assert mod.dumps is json.dumps
    real = json.dumps
    with monkeypatch.context() as patch:
        patch.setattr(mod, "dumps", lambda *_: "patched")              # patching goes to the real module
        assert json.dumps({}) == "patched"
    assert json.dumps is real                                          # and undoing it restores the module


def test_inspecting_a_lazy_model_does_not_build_it(monkeypatch):
    class Real:
        def invoke(self, x, **kw):
            return x, kw
    built = []
    monkeypatch.setattr(llm, "chat_model", lambda *a, **k: built.append(1) or Real())
    model = llm.LazyChatModel(lambda: "google_genai:x")
    assert callable(model.invoke) and getattr(model, "__wrapped__", None) is None and not built
    assert model.invoke("hi", stop=["x"]) == ("hi", {"stop": ["x"]}) and built == [1]
