"""Realistic retrieval eval: real requests instead of questions generated from single chunks.

  python -m ml_researcher.realistic build [--limit N]   pool candidates for each query and have the judge grade
                                                        them -> evals/realistic.jsonl (resumable)
  python -m ml_researcher.realistic review              evals/realistic_review.md, to check the labels by eye
  python -m ml_researcher.realistic eval [--modes vector,hybrid,rerank] [--index main] [--neighbors 0]

Queries (evals/realistic_queries.jsonl): the user's own questions from saved conversations, word for word
(typos, several questions in one, "refer my notes"), plus notes searches the researchers actually sent (from
the logs). The golden set (evaluate.py) asks questions written from one chunk, so they reuse that chunk's words
and favour the current chunking; these don't.

Labels come from pooling: the top POOL passages of vector, keyword, hybrid and reranked search are merged and
the judge grades each (2 = answers the request or one part of it, 1 = supporting) and copies the passage's most
relevant sentence verbatim. A label is that QUOTE, not a chunk id, so the same set scores any chunking or
embedding: a retrieved passage counts as finding a label when it contains the quote (>= MATCH of its word
3-grams). Pooling only sees what today's retrievers find; review the labels (and fix them by hand) before
trusting small differences.

Requests (build, paced at BATCH_RPS): per query 1 query embedding, 1 Cohere rerank, 1 judge call.
eval: per query 1 embedding (cached across modes) and 1 Cohere call per rerank mode.
"""
import argparse
import json
import math
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from tqdm import tqdm

from . import config, ratelimit, rerank, store_chroma
from .evaluate import EVAL_DIR, MODES, _counting_rerank, _rerank_failures, _run_dir, _save, _use_index
from .llm import chat_model, structured
from .prompts import prompt

QUERIES = EVAL_DIR / "realistic_queries.jsonl"
LABELS = EVAL_DIR / "realistic.jsonl"
REVIEW = EVAL_DIR / "realistic_review.md"
POOL = 10                       # top passages taken from each retriever
PASSAGE_CHARS = 1800            # per passage shown to the judge
MATCH = 0.8                     # share of a quote's word 3-grams a passage must contain to count as finding it
KS = (1, 3, 5, 10)
_W = re.compile(r"[a-z0-9]+")


class Label(BaseModel):
    n: int = Field(description="passage number")
    grade: int = Field(description="2 = answers the request or one part of it, 1 = supporting material")
    quote: str = Field(description="the passage's most relevant sentence or formula, copied verbatim")


class Judgement(BaseModel):
    covered: bool = Field(description="false if no passage gives a useful part of the answer")
    relevant: list[Label] = Field(default_factory=list)


def _grams(text: str) -> set:
    w = _W.findall(text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)} or ({tuple(w)} if w else set())


def contains(passage: str, quote: str, grams: dict | None = None) -> bool:
    """True if the passage holds the quote (word 3-grams, so whitespace, case and LaTeX spacing don't matter)."""
    q = _grams(quote)
    p = grams.get(passage) if grams is not None else None
    if p is None:
        p = _grams(passage)
        if grams is not None:
            grams[passage] = p
    return bool(q) and len(q & p) / len(q) >= MATCH


def _load(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []


def _search(query: str, mode: str, top_k: int, neighbors: int = 0) -> list:
    hybrid, rerank, _ = MODES[mode]
    store_chroma.HYBRID, store_chroma.RERANK = hybrid, rerank       # search() reads these per call
    try:
        return store_chroma.NOTES.search(query, top_k=top_k, neighbors=neighbors)
    finally:
        store_chroma.HYBRID, store_chroma.RERANK = config.HYBRID, config.RERANK


def _keyword_only(query: str, n: int) -> list:
    kw, _ = store_chroma.NOTES.keyword_index()
    ids = kw.top(query, n)
    if not ids:
        return []
    got = store_chroma.NOTES.collection().get(ids=ids, include=["documents", "metadatas"])
    by_id = {i: (d, m) for i, d, m in zip(got["ids"], got["documents"], got["metadatas"], strict=True)}
    return [{"id": i, "name": by_id[i][1]["name"], "path": by_id[i][1]["path"], "chunk": by_id[i][1]["chunk"],
             "text": by_id[i][0]} for i in ids if i in by_id]


def pool(query: str) -> list:
    """Union of the top POOL passages from vector, keyword, hybrid and reranked search, best-ranked first."""
    lists = [_search(query, "rerank", POOL), _search(query, "hybrid", POOL), _search(query, "vector", POOL),
             _keyword_only(query, POOL)]
    seen, out = set(), []
    for rank in range(POOL):                    # interleave, so no retriever's tail crowds out another's head
        for lst in lists:
            if rank < len(lst) and lst[rank]["id"] not in seen:
                seen.add(lst[rank]["id"])
                out.append(lst[rank])
    return out


def judge(llm, query: str, passages: list) -> tuple[Judgement, int]:
    """Grade the pooled passages; returns the judgement with unverifiable quotes dropped, and how many were."""
    from .graph import _busy_retry
    body = "\n\n".join(f"[{n}] ({p['name']})\n{p['text'][:PASSAGE_CHARS]}" for n, p in enumerate(passages, 1))
    msgs = [SystemMessage(prompt("REALISTIC_JUDGE")), HumanMessage(f"REQUEST:\n{query}\n\nPASSAGES:\n{body}")]
    out = _busy_retry("realistic_judge", lambda: structured(llm, Judgement).invoke(msgs))
    keep, dropped = [], 0
    for lab in out.relevant:
        ok = 1 <= lab.n <= len(passages) and lab.grade in (1, 2) and contains(passages[lab.n - 1]["text"], lab.quote)
        if ok:
            keep.append(lab)
        else:
            dropped += 1                         # quote not found in its passage (paraphrased): can't be matched
    out.relevant = keep
    return out, dropped


def build(args):
    queries = _load(Path(args.queries))[: args.limit]
    done = {r["qid"] for r in _load(LABELS)}
    todo = [q for q in queries if q["qid"] not in done]
    google_min = len(todo) * 2 / max(config.BATCH_RPS, .01) / 60          # 1 embedding + 1 judge call each
    cohere_min = len(todo) / config.COHERE_RPM if config.COHERE_RPM else 0
    print(f"{len(queries)} queries, {len(done)} labelled, {len(todo)} to go: about {len(todo)} judge calls, "
          f"{len(todo)} query embeddings and {len(todo)} Cohere calls (~{max(google_min, cohere_min):.0f} min: "
          f"Google at {config.BATCH_RPS}/s, Cohere at {config.COHERE_RPM}/min)")
    if not todo or args.dry_run:
        return
    ratelimit.batch_mode()
    llm = chat_model(config.JUDGE_MODEL, effort="low")
    dropped_total = 0
    for q in tqdm(todo, desc="pool + judge", dynamic_ncols=True):
        passages = pool(q["query"])
        verdict, dropped = judge(llm, q["query"], passages)
        dropped_total += dropped
        labels = [{"grade": lab.grade, "quote": lab.quote, "name": passages[lab.n - 1]["name"],
                   "path": passages[lab.n - 1]["path"], "chunk": passages[lab.n - 1]["chunk"]}
                  for lab in sorted(verdict.relevant, key=lambda lab: -lab.grade)]
        row = {**q, "covered": verdict.covered and bool(labels), "labels": labels, "pool": len(passages),
               "judge": config.JUDGE_MODEL, "quotes_dropped": dropped}
        with LABELS.open("a", encoding="utf-8") as f:            # saved per query: an interrupted build resumes
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows = _load(LABELS)
    print(f"{LABELS}: {len(rows)} queries, {sum(r['covered'] for r in rows)} covered by the notes, "
          f"{sum(len(r['labels']) for r in rows)} labels; {dropped_total} quotes dropped (not verbatim)")
    review(args)


def review(args):
    rows = _load(LABELS)
    lines = ["# Realistic eval labels", "",
             "Check each label; to fix one, edit `evals/realistic.jsonl` (set `grade` to 0 to drop a label, or "
             "`covered` to false). Grades: 2 = answers the request or a part of it, 1 = supporting.", ""]
    for r in rows:
        lines += [f"## {r['qid']} ({r['source']}){'' if r['covered'] else ' (not covered by the notes)'}", "",
                  "> " + r["query"].replace("\n", " "), ""]
        lines += [f"- **{lab['grade']}** `{lab['name']}#{lab['chunk']}`: {lab['quote'].replace(chr(10), ' ')}"
                  for lab in r["labels"]] + [""]
    REVIEW.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REVIEW}")


def score(hits: list, labels: list, cache: dict) -> dict:
    """Each label counts once, at the first rank whose passage contains its quote."""
    found_at = {}
    for rank, h in enumerate(hits, 1):
        for j, lab in enumerate(labels):
            if j not in found_at and contains(h["text"], lab["quote"], cache):
                found_at[j] = rank
    main = [j for j, lab in enumerate(labels) if lab["grade"] == 2] or list(range(len(labels)))
    ideal = sorted((lab["grade"] for lab in labels), reverse=True)
    out = {}
    first = min((found_at[j] for j in main if j in found_at), default=None)
    out["mrr"] = 1 / first if first else 0.0
    for k in KS:
        out[f"hit@{k}"] = float(first is not None and first <= k)
        out[f"recall@{k}"] = sum(1 for j in found_at if found_at[j] <= k) / len(labels)
    gains = [0.0] * len(hits)
    for j, rank in found_at.items():
        gains[rank - 1] += labels[j]["grade"]
    dcg = sum(g / math.log2(r + 1) for r, g in enumerate(gains[:10], 1))
    idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal[:10], 1))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    return out


def evaluate(args):
    from .graph import shown_result
    rows = [r for r in _load(LABELS) if r["covered"]]
    for r in rows:
        r["labels"] = [lab for lab in r["labels"] if lab.get("grade", 0) > 0]
    rows = [r for r in rows if r["labels"]]
    if not rows:
        raise SystemExit(f"no labelled queries in {LABELS}: run `python -m ml_researcher.realistic build` first")
    _use_index(args.index)
    modes = args.modes.split(",")
    if any(MODES[m][1] for m in modes) and not rerank.available():
        print("COHERE_API_KEY not set: skipping the rerank modes")
        modes = [m for m in modes if not MODES[m][1]]
        if not modes:
            raise SystemExit("no modes left to evaluate")
    rerank.rerank = _counting_rerank
    print(f"{len(rows)} labelled queries | modes {modes} | Cohere calls: "
          f"{len(rows) * sum(MODES[m][1] for m in modes)}")
    ratelimit.batch_mode()
    run, out, summary, cache = _run_dir("realistic"), [], {}, {}
    for mode in modes:
        per, failures_before = [], _rerank_failures()
        for r in tqdm(rows, desc=mode, dynamic_ncols=True):
            hits = _search(r["query"], mode, 10, args.neighbors)
            if args.neighbors:                     # widened passages: score them as the agent sees them, cut to fit
                hits = shown_result({"status": "ok", "hits": hits})[0]["hits"]
            s = score(hits, r["labels"], cache)
            per.append((r["source"], s))
            out.append({"qid": r["qid"], "source": r["source"], "mode": mode, **s,
                        "retrieved": [f"{h['name']}#{h['chunk']}" for h in hits]})
        if failed := _rerank_failures() - failures_before:
            print(f"WARNING: {failed} rerank call(s) failed in mode {mode}; those queries used the fused order")
        summary[mode] = {"rerank_failures": failed}
        for group in ("all", "user", "tool"):
            sub = [s for src, s in per if group in ("all", src)]
            if sub:
                summary[mode][group] = {"n": len(sub), **{k: round(sum(s[k] for s in sub) / len(sub), 3)
                                                          for k in sub[0]}}
    cols = ["hit@1", "hit@5", "recall@5", "recall@10", "mrr", "ndcg@10"]
    for group in ("all", "user", "tool"):
        print(f"\n{group} (n={summary[modes[0]].get(group, {}).get('n', 0)})")
        print(f"{'mode':<10}" + "".join(f"{c:>11}" for c in cols))
        for m in modes:
            if group in summary[m]:
                print(f"{m:<10}" + "".join(f"{summary[m][group][c]:>11.3f}" for c in cols))
    _save(run, out, summary, {"cmd": "realistic", "index": store_chroma.NOTES.name, "modes": modes,
                              "neighbors": args.neighbors, "labels": str(LABELS), "queries": len(rows)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="pool + judge -> evals/realistic.jsonl")
    b.add_argument("--queries", default=str(QUERIES))
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--dry-run", action="store_true", help="print the request estimate and stop")
    sub.add_parser("review", help="write evals/realistic_review.md")
    e = sub.add_parser("eval", help="score retrieval modes against the labels")
    e.add_argument("--modes", default="vector,hybrid,rerank")
    e.add_argument("--index", default="main", help="main, or a pilot index (e.g. pilot_chunk)")
    e.add_argument("--neighbors", type=int, default=0, help="score the widened passages the agent sees")
    args = ap.parse_args()
    {"build": build, "review": review, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
