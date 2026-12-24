"""Realistic eval: labels are verbatim quotes, matched in any chunking; scoring counts each label once."""
import json
from types import SimpleNamespace

import pytest

from ml_researcher import evaluate, realistic, rerank, store_chroma


def test_contains_ignores_spacing_case_and_chunk_boundaries():
    quote = "The Fisher information is the variance of the score, $I(\\theta)=\\mathrm{Var}[\\nabla \\log p]$."
    assert realistic.contains("Intro text.\n\nthe  FISHER information is the variance of the score, "
                              "$I(\\theta) = \\mathrm{Var}[\\nabla\\log p]$. More.", quote)
    assert not realistic.contains("The Fisher information matrix appears in natural gradient descent.", quote)


def test_score_counts_each_label_once_and_grades_ndcg():
    labels = [{"grade": 2, "quote": "alpha beta gamma delta epsilon"},
              {"grade": 1, "quote": "one two three four five"}]
    hits = [{"text": "unrelated words here"}, {"text": "x alpha beta gamma delta epsilon y"},
            {"text": "again alpha beta gamma delta epsilon"}, {"text": "one two three four five"}]
    s = realistic.score(hits, labels, {})
    assert s["mrr"] == 0.5 and s["hit@1"] == 0.0 and s["hit@3"] == 1.0
    assert s["recall@3"] == 0.5 and s["recall@5"] == 1.0
    assert 0 < s["ndcg@10"] < 1


def test_judge_drops_paraphrased_quotes(monkeypatch):
    passages = [{"name": "a.pdf", "text": "Squared error is minimised by the conditional mean E[x|y]."},
                {"name": "b.pdf", "text": "Something else entirely about trees and boosting."}]
    verdict = realistic.Judgement(covered=True, relevant=[
        realistic.Label(n=1, grade=2, quote="Squared error is minimised by the conditional mean E[x|y]."),
        realistic.Label(n=2, grade=1, quote="boosting builds trees on residuals of the previous model"),
        realistic.Label(n=7, grade=2, quote="out of range passage number here")])
    monkeypatch.setattr(realistic, "structured", lambda llm, schema: SimpleNamespace(invoke=lambda m: verdict))
    out, dropped = realistic.judge(None, "posterior mean", passages)
    assert [lab.n for lab in out.relevant] == [1] and dropped == 2


@pytest.fixture
def eval_run(tmp_path, monkeypatch):
    """run(modes) -> the saved summary, for 3 labelled queries. The month's Cohere calls are used up after the first."""
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"qid": f"q{i}", "source": "user", "query": "q", "covered": True, "labels": [
        {"grade": 2, "quote": "alpha beta gamma delta"}]}) + "\n" for i in range(3)))
    answers = iter([[(0, 0.9)]])

    def search(query, top_k, neighbors):
        if store_chroma.RERANK:
            rerank.rerank(query, ["alpha beta gamma delta"], top_k)
        return [{"name": "a.md", "chunk": 0, "text": "alpha beta gamma delta"}]
    monkeypatch.setattr(evaluate, "_rerank_real", lambda *a: next(answers, None))
    monkeypatch.setattr(rerank, "rerank", evaluate._rerank_real)    # evaluate() puts the counting one here
    monkeypatch.setattr(rerank, "available", lambda: True)
    monkeypatch.setattr(realistic, "LABELS", labels)
    monkeypatch.setattr(realistic, "_use_index", lambda name: None)
    monkeypatch.setattr(realistic, "_run_dir", lambda name: tmp_path)
    monkeypatch.setattr(realistic.ratelimit, "batch_mode", lambda: None)
    monkeypatch.setattr(store_chroma, "NOTES", SimpleNamespace(name="notes", search=search))

    def run(modes):
        realistic.evaluate(SimpleNamespace(modes=modes, index="main", neighbors=0))
        return json.loads((tmp_path / "summary.json").read_text())["summary"]
    return run


def test_eval_warns_about_reranks_that_did_not_happen_and_saves_the_count(eval_run, capsys):
    summary = eval_run("hybrid,rerank")
    assert (summary["hybrid"]["rerank_failures"], summary["rerank"]["rerank_failures"]) == (0, 2)
    assert summary["rerank"]["all"]["n"] == 3
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1
    assert "WARNING: 2 rerank call(s) failed in mode rerank; those queries used the fused order" in out


def test_eval_without_a_cohere_key_has_no_rerank_scores(eval_run, monkeypatch, capsys):
    monkeypatch.setattr(rerank, "available", lambda: False)
    assert list(eval_run("hybrid,rerank")) == ["hybrid"]
    assert "COHERE_API_KEY not set: skipping the rerank modes" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no modes left"):
        eval_run("rerank")
