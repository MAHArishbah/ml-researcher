"""Realistic eval: labels are verbatim quotes, matched in any chunking; scoring counts each label once."""
from types import SimpleNamespace

from ml_researcher import realistic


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
