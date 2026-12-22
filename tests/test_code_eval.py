"""Code search eval: queries come from the AST, labels are path + symbol, and call sites are scored on recall."""
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml_researcher import code_eval

ALPHA = '''import os

SETTINGS = load_settings(os.environ)


def load_settings(env):
    return dict(env)


class Trainer:
    def fit_model(self):
        return load_settings({})


def outer():
    def inner():
        return Trainer().fit_model()
    return inner()
'''


def test_exact_queries_label_every_definition_and_call_site():
    rows = code_eval.exact_queries([("alpha/a.py", ALPHA), ("beta/broken.py", "def (")], 10, 10, seed=1)
    by_query = {r["query"]: r for r in rows}
    assert by_query["where is fit_model defined"]["gold"] == ["alpha/a.py :: Trainer.fit_model"]
    assert by_query["where is load_settings called"]["gold"] == ["alpha/a.py :: <module>",
                                                                "alpha/a.py :: Trainer.fit_model"]
    assert by_query["where is fit_model called"]["gold"] == ["alpha/a.py :: outer"]    # nested: the indexed unit
    assert "where is environ called" not in by_query                                   # not defined in the code
    assert rows == code_eval.exact_queries([("alpha/a.py", ALPHA)], 10, 10, seed=1)


def test_queries_are_spread_over_projects():
    files = [("big/a.py", "\n".join(f"def helper_{i}(): pass" for i in range(50))),
             ("small/b.py", "def lonely(): pass")]
    assert "lonely" in [r["name"] for r in code_eval.exact_queries(files, 4, 0, seed=1)]


def _hit(symbol, text, path="alpha/a.py"):
    return {"id": "re-indexed:9", "rel_path": path, "symbol": symbol, "text": text}


def test_scores_by_path_and_symbol_with_recall_only_for_calls():
    called = {"type": "called", "name": "load_settings",
              "gold": ["alpha/a.py :: <module>", "alpha/a.py :: Trainer.fit"]}
    hits = [_hit("load_settings", "def load_settings(env):"),                         # the definition is not a call
            _hit("Trainer", "class Trainer:\n def fit(self):\n  load_settings({})")]    # whole class: holds the method
    s = code_eval.score(hits, called)
    assert (s["hit@1"], s["hit@5"], s["mrr"], s["recall@5"]) == (0.0, 1.0, 0.5, 0.5)

    defined = {"type": "defined", "name": "outer", "gold": ["alpha/a.py :: outer"]}
    s = code_eval.score([_hit("outer (part 2)", "return inner()"), _hit("outer", "def outer():", "other/a.py"),
                         _hit("outer (part 1)", "def outer():")], defined)
    assert s["mrr"] == pytest.approx(1 / 3) and "recall@5" not in s

    intent = {"type": "intent", "gold": ["alpha/a.py :: Trainer.fit"]}
    assert code_eval.score([_hit("Trainer.fit", "x")], intent)["hit@1"] == 1.0
    assert code_eval.score([_hit("Trainer.fitting", "x")], intent)["hit@5"] == 0.0


def test_eval_runs_in_batch_mode_and_reports_each_type(monkeypatch, tmp_path):
    rows = [{"qid": "d1", "type": "defined", "name": "outer", "query": "where is outer defined",
             "gold": ["alpha/a.py :: outer"]},
            {"qid": "i1", "type": "intent", "query": "where do I train", "gold": ["alpha/a.py :: Trainer"]}]
    events, saved = [], {}
    monkeypatch.setattr(code_eval, "load_queries", lambda: rows)
    monkeypatch.setattr(code_eval.ratelimit, "batch_mode", lambda: events.append("paced"))
    monkeypatch.setattr(code_eval.codeindex, "search",
                        lambda q, k: events.append(q) or [_hit("outer", "def outer():")])
    monkeypatch.setattr(code_eval.ev, "_run_dir", lambda kind: tmp_path)
    monkeypatch.setattr(code_eval.ev, "_save", lambda run, out, summary, params: saved.update(summary))
    monkeypatch.setattr(code_eval.rerank, "rerank", None)
    monkeypatch.setattr(code_eval.tools, "find_in_my_code",
                        lambda text: {"status": "ok", "hits": [_hit("outer", f"def {text}():")], "total_matches": 1})
    code_eval.evaluate(SimpleNamespace(modes="hybrid,live", limit=None))
    assert events[0] == "paced" and len(events) == 3                       # live search never touches the index
    assert saved["live"]["defined"]["hit@1"] == 1.0 and "intent" not in saved["live"]
    assert saved["hybrid"]["defined"]["hit@1"] == 1.0 and saved["hybrid"]["intent"]["hit@1"] == 0.0


def test_private_eval_files_are_ignored_by_git():
    root = Path(code_eval.__file__).resolve().parent.parent
    if not (root / ".git").exists():
        pytest.skip("not a git checkout")
    private = ["evals/code_exact.jsonl", "evals/code_intent.jsonl", "evals/runs/20270101-000000-code/per_query.jsonl"]
    out = subprocess.run(["git", "check-ignore", *private], cwd=root, capture_output=True, text=True)
    assert out.stdout.split() == private
