"""Offline evaluation of notes retrieval and of answers grounded in it.

    python -m ml_researcher.evaluate build --root /mnt/e/AI_ML/ML --n 100   # golden set (LLM-written Q/A)
    python -m ml_researcher.evaluate retrieval                               # recall/precision/MRR/DCG/nDCG @k
    python -m ml_researcher.evaluate generation --limit 30                   # DeepEval: faithfulness, relevancy,
                                                                             #   correctness
Golden items come from random indexed files under --root:
  single-hop: a question written from one chunk;
  multi-hop:  a question that needs one chunk AND its closest chunk from a *different* file.
Relevance is chunk-level (identical copies of a gold chunk elsewhere count too) and, more leniently, file-level.
The golden set (evals/golden.jsonl) and run results (evals/runs/<time>-<kind>/) are kept in the project.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from tqdm import tqdm

from . import config, ratelimit, rerank, store_chroma
from .config import DOCS_DIR, JUDGE_MODEL, MAIN_MODEL
from .llm import chat_model, structured, text_of
from .logging_config import setup_logging
from .prompts import prompt
from .readers import to_wsl_path

EVAL_DIR = Path(__file__).resolve().parent.parent / "evals"      # golden set + runs/, kept in the project
GOLDEN = EVAL_DIR / "golden.jsonl"
KS = (1, 3, 5, 10)
MIN_CHARS = 500                  # skip tiny chunks (titles, captions) as question sources
DUPLICATE_SIM = 0.97             # a multi-hop partner this similar is a copy, not a second hop
WORKERS = 4                      # default parallel LLM/search calls (--workers)
GENERATION_METRICS = ("faithfulness", "answer_relevancy", "answer_correctness")

WRITER = None                    # lazy: `evaluate retrieval` and unit tests never instantiate chat models
JUDGE = None
ANSWERER = None
_model_lock = threading.Lock()


def _writer():
    global WRITER
    with _model_lock:
        if WRITER is None:
            WRITER = chat_model(JUDGE_MODEL, effort="low")
    return WRITER


def _judge():
    global JUDGE
    with _model_lock:
        if JUDGE is None:
            JUDGE = chat_model(JUDGE_MODEL, effort="low")
    return JUDGE


def _answerer():
    global ANSWERER
    with _model_lock:
        if ANSWERER is None:
            ANSWERER = chat_model(MAIN_MODEL, effort="low")
    return ANSWERER


# ---------------------------------------------------------------- golden set

class QA(BaseModel):
    skip: bool = Field(description="true if no good question can be written (table of contents, references, "
                                   "index, boilerplate, code only, too fragmentary, or passages unrelated)")
    question: str = Field(description="the question (empty string only if skip)")
    answer: str = Field(description="reference answer to the question in 1-3 sentences (empty string only if skip)")


RULES = prompt("EVAL_RULES")

SINGLE_PROMPT = prompt("EVAL_SINGLE", rules=RULES)

MULTI_PROMPT = prompt("EVAL_MULTI", rules=RULES)


def _text_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode()).hexdigest()


def _load_chunks() -> tuple[list, dict]:
    """All chunks in the index, plus text-hash -> ids (to treat identical copies of a chunk as equivalent)."""
    data = store_chroma.get_all(["documents", "metadatas"])
    chunks, twins = [], defaultdict(list)
    for i, doc, meta in zip(data["ids"], data["documents"], data["metadatas"], strict=True):
        chunks.append({"id": i, "text": doc, **meta})
        twins[_text_hash(doc)].append(i)
    return chunks, twins


def _partner(chunk: dict) -> tuple:
    """Closest chunk from another file (the second hop), skipping near-copies. Returns (chunk, similarity)."""
    col = store_chroma._collection()
    emb = col.get(ids=[chunk["id"]], include=["embeddings"])["embeddings"][0]
    res = col.query(query_embeddings=[emb], n_results=10, where={"path": {"$ne": chunk["path"]}},
                    include=["documents", "metadatas", "distances"])
    for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0],
                                  strict=True):
        sim = 1 - dist
        if (sim < DUPLICATE_SIM and len(doc) >= MIN_CHARS and meta["name"] != chunk["name"]   # same name = copy
                and _text_hash(doc) != _text_hash(chunk["text"])):
            return {"id": i, "text": doc, **meta}, round(sim, 3)
    return None, None


def _write_item(cand: dict) -> dict | None:
    """Ask the LLM for a Q/A pair from the candidate's chunk(s); None if it declines or fails."""
    hops = cand["chunks"]
    if len(hops) == 1:
        msgs = [SystemMessage(SINGLE_PROMPT), HumanMessage(hops[0]["text"])]
    else:
        msgs = [SystemMessage(MULTI_PROMPT),
                HumanMessage(f"Passage A:\n{hops[0]['text']}\n\nPassage B:\n{hops[1]['text']}")]
    from .graph import _busy_retry
    qa = None
    for attempt in (1, 2):                                   # occasional empty/invalid JSON: retry once
        try:
            qa = _busy_retry("eval_writer", lambda: structured(_writer(), QA).invoke(msgs))
            break
        except Exception as e:
            if attempt == 2:
                tqdm.write(f"  writer failed: {type(e).__name__}: {str(e)[:120]}")
                return None
    if qa is None or qa.skip or not qa.question.strip() or not qa.answer.strip():
        return None
    return {"type": "single" if len(hops) == 1 else "multi_hop",
            "question": qa.question.strip(), "reference_answer": qa.answer.strip(),
            "evidence": [{"id": h["id"], "path": h["path"], "name": h["name"], "chunk": h["chunk"],
                          "twins": h["twins"], "text": h["text"]} for h in hops],
            **({"hop_similarity": cand["sim"]} if len(hops) > 1 else {})}


def build(args):
    out = Path(args.out)
    if out.exists() and not args.force:
        sys.exit(f"{out} exists; pass --force to overwrite (or --out elsewhere)")
    root = str(to_wsl_path(args.root)).rstrip("/") + "/"
    rng = random.Random(args.seed)
    chunks, twins = _load_chunks()
    by_file = defaultdict(list)
    for c in chunks:
        if c["path"].startswith(root) and len(c["text"]) >= MIN_CHARS:
            c["twins"] = twins[_text_hash(c["text"])]
            by_file[c["path"]].append(c)
    files = sorted(by_file)
    rng.shuffle(files)
    if not files:
        sys.exit(f"no indexed chunks under {root}")
    n_multi = round(args.n * args.multi_hop)
    n_single = args.n - n_multi
    print(f"{len(chunks)} chunks indexed, {len(files)} files under {root} | "
          f"target {n_single} single-hop + {n_multi} multi-hop")

    # spare candidates: the writer skips unsuitable chunks (TOCs, references, ...) and unrelated pairs (more often)
    n_single_cands, n_multi_cands = math.ceil(n_single * 1.6), math.ceil(n_multi * 3)
    picks, seen = [], set()
    for i in range(n_single_cands + n_multi_cands):
        c = rng.choice(by_file[files[i % len(files)]])   # one random chunk per random file (files reused if few)
        if c["id"] not in seen:
            seen.add(c["id"])
            picks.append(c)
    cands = [{"chunks": [c]} for c in picks[:n_single_cands]]
    for c in tqdm(picks[n_single_cands:], desc="finding second hops", dynamic_ncols=True):
        p, sim = _partner(c)
        if p:
            p["twins"] = twins[_text_hash(p["text"])]
            cands.append({"chunks": [c, p], "sim": sim})

    with ThreadPoolExecutor(args.workers) as ex:
        items = list(tqdm(ex.map(_write_item, cands), total=len(cands), desc="writing Q/A", dynamic_ncols=True))
    singles = [it for it in items if it and it["type"] == "single"][:n_single]
    multis = [it for it in items if it and it["type"] == "multi_hop"][:n_multi]
    golden = singles + multis
    rng.shuffle(golden)                                      # so --limit N still gets a mix of both types
    for k, it in enumerate(golden, 1):
        it["qid"] = f"q{k:03d}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for it in golden:
            f.write(json.dumps({"qid": it.pop("qid"), **it}, ensure_ascii=False) + "\n")
    print(f"wrote {len(singles)} single-hop + {len(multis)} multi-hop questions to {out}")
    if len(golden) < args.n:
        print("  (fewer than requested: the writer skipped many chunks; re-run with a larger --n or another --seed)")


def load_golden(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- retrieval metrics

def score_ranking(matches: list, n_gold: int, ks=KS) -> dict:
    """matches[r] = index of the gold evidence that result r+1 matches, or None if irrelevant.

    recall@k     distinct gold items found in top k / all gold items
    precision@k  relevant results in top k / k
    hit@k        at least one gold item in top k
    mrr          1 / rank of the first relevant result (0 if none)
    dcg@k        sum over distinct gold items found of 1/log2(rank+1);  ndcg@k = dcg / ideal dcg
    multi-hop only: all@k = every hop found in top k;  mrr_all = 1 / rank at which the last hop appears
    """
    first = {}
    for rank, g in enumerate(matches, 1):
        if g is not None and g not in first:
            first[g] = rank
    out = {"mrr": 1 / min(first.values()) if first else 0.0}
    if n_gold > 1:
        out["mrr_all"] = 1 / max(first.values()) if len(first) == n_gold else 0.0
    for k in ks:
        ranks = [r for r in first.values() if r <= k]
        dcg = sum(1 / math.log2(r + 1) for r in ranks)
        ideal = sum(1 / math.log2(r + 1) for r in range(1, min(n_gold, k) + 1))
        out[f"recall@{k}"] = len(ranks) / n_gold
        out[f"precision@{k}"] = sum(g is not None for g in matches[:k]) / k
        out[f"hit@{k}"] = float(bool(ranks))
        out[f"dcg@{k}"] = dcg
        out[f"ndcg@{k}"] = dcg / ideal
        if n_gold > 1:
            out[f"all@{k}"] = float(len(ranks) == n_gold)
    return out


def _judge_results(item: dict, results: list) -> dict:
    """Score one ranked result list at chunk level and file level."""
    chunk_of = {t: g for g, ev in enumerate(item["evidence"]) for t in ev["twins"] + [ev["id"]]}
    paths = list(dict.fromkeys(ev["path"] for ev in item["evidence"]))   # distinct gold files, in order
    file_of = {p: g for g, p in enumerate(paths)}
    return {"chunk": score_ranking([chunk_of.get(r["id"]) for r in results], len(item["evidence"])),
            "file": score_ranking([file_of.get(r["path"]) for r in results], len(paths))}


def _mean(rows: list) -> dict:
    keys = {k for r in rows for k in r}
    return {k: sum(r[k] for r in rows if k in r) / sum(k in r for r in rows) for k in sorted(keys)}


def _print_table(title: str, summary: dict, modes: list):
    groups = ["all", "single", "multi_hop"]
    cols = [(m, g) for m in modes for g in groups]
    print(f"\n{title}")
    print(f"{'':<14}" + "".join(f"{m[:6] + '/' + {'all': 'all', 'single': '1hop', 'multi_hop': 'mhop'}[g]:>13}"
                                for m, g in cols))
    order = ["mrr", "mrr_all"] + [f"{m}@{k}" for m in ("hit", "recall", "precision", "ndcg", "dcg", "all")
                                  for k in KS]
    for key in order:
        vals = [summary[m][g].get(key) for m, g in cols]
        if any(v is not None for v in vals):
            print(f"{key:<14}" + "".join(f"{'-' if v is None else f'{v:.3f}':>13}" for v in vals))


MODES = {   # mode -> (hybrid, rerank, multi-query rewrites)
    "vector": (False, False, 0), "hybrid": (True, False, 0), "rerank": (True, True, 0),
    "multi": (True, False, 2), "multi-rerank": (True, True, 2)}


def _use_index(name: str):
    """--index: main (the app's notes index) or a pilot index (see `pilot`)."""
    if name != "main":
        store_chroma.NOTES = store_chroma.notes_index(f"notes_{name}", contextual=name.endswith("ctx"))
        if store_chroma.NOTES.count() == 0:
            raise SystemExit(f"index notes_{name} is empty: run `python -m ml_researcher.evaluate pilot` first")
    print(f"index: {store_chroma.NOTES.name} ({store_chroma.NOTES.count():,} chunks)")


def _rerank_failures() -> int:
    return _rerank_counter["n"]


_rerank_counter = {"n": 0}
_rerank_real = rerank.rerank


def _counting_rerank(*a, **k):
    out = _rerank_real(*a, **k)
    if out is None:                                   # a silent fallback to fused order would skew the scores
        _rerank_counter["n"] += 1
    return out


def retrieval(args):
    from . import expand
    golden = load_golden(args.golden)[: args.limit]
    _use_index(args.index)
    modes = args.modes.split(",")
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise SystemExit(f"unknown mode(s) {unknown}; use: {', '.join(MODES)}")
    if any(MODES[m][1] for m in modes) and not rerank.available():
        print("COHERE_API_KEY not set: skipping the rerank modes")
        modes = [m for m in modes if not MODES[m][1]]
    rerank.rerank = _counting_rerank
    run = _run_dir("retrieval")
    per_query, summary = [], {}
    kmax = max(KS)
    for mode in modes:
        hybrid, use_rerank, n_alt = MODES[mode]
        store_chroma.HYBRID, store_chroma.RERANK = hybrid, use_rerank   # search() reads these per call
        if store_chroma.HYBRID:
            store_chroma._keyword_index()                 # build BM25 once up front, not inside the threads
        failures_before = _rerank_failures()
        # Cohere throttles parallel calls (and a failed rerank silently keeps the fused order): rerank modes
        # run one query at a time.
        workers = 1 if use_rerank else args.workers

        def run_one(it, n_alt=n_alt):
            alts = expand.rewrites(it["question"], n_alt) if n_alt else ()
            return store_chroma.search(it["question"], top_k=kmax, alternates=alts)
        t0 = time.monotonic()
        with ThreadPoolExecutor(workers) as ex:
            ranked = list(tqdm(ex.map(run_one, golden), total=len(golden), desc=f"retrieval ({mode})",
                               dynamic_ncols=True))
        secs = time.monotonic() - t0
        if (failed := _rerank_failures() - failures_before):
            print(f"WARNING: {failed} rerank call(s) failed in mode {mode}; those queries used the fused order")
        scores = [_judge_results(it, res) for it, res in zip(golden, ranked, strict=True)]
        for it, res, sc in zip(golden, ranked, scores, strict=True):
            per_query.append({"qid": it["qid"], "type": it["type"], "mode": mode, "question": it["question"],
                              "retrieved": [f"{r['name']}#{r['id'].split(':')[1]}" for r in res], **sc})
        summary[mode] = {"seconds_per_query": round(secs / max(len(golden), 1), 3), "index": store_chroma.NOTES.name,
                         "rerank_failures": _rerank_failures() - failures_before}
        for level in ("chunk", "file"):
            summary[mode][level] = {
                g: _mean([sc[level] for it, sc in zip(golden, scores, strict=True) if g in ("all", it["type"])])
                for g in ("all", "single", "multi_hop")}
    store_chroma.HYBRID, store_chroma.RERANK = config.HYBRID, config.RERANK

    n_multi = sum(it["type"] == "multi_hop" for it in golden)
    print(f"\n{len(golden)} questions ({len(golden) - n_multi} single-hop, {n_multi} multi-hop) | "
          + " | ".join(f"{m}: {summary[m]['seconds_per_query']}s/query" for m in modes))
    for level, title in (("chunk", "CHUNK level (the exact passage, or an identical copy, must be retrieved)"),
                         ("file", "FILE level (any chunk from the right file counts)")):
        _print_table(title, {m: summary[m][level] for m in modes}, modes)
    _save(run, per_query, summary, vars(args))


# ---------------------------------------------------------------- generation metrics (DeepEval)

ANSWER_PROMPT = prompt("EVAL_ANSWER")


NEIGHBORS = {"n": config.NEIGHBOR_HITS}   # --neighbors: the best n hits come with the chunks around them


def _answer(item: dict, top_k: int) -> dict:
    from .graph import _busy_retry, shown_result
    hits = store_chroma.search(item["question"], top_k=top_k, neighbors=NEIGHBORS["n"])
    hits = shown_result({"status": "ok", "hits": hits})[0]["hits"]      # long passages are shortened to fit
    contexts = [h["text"] for h in hits]                  # exactly what the agent's notes tool sees
    notes = "\n\n".join(f"[{n}] ({h['name']})\n{h['text']}" for n, h in enumerate(hits, 1))
    reply = _busy_retry("eval_answer", lambda: _answerer().invoke(
        [SystemMessage(ANSWER_PROMPT), HumanMessage(f"Excerpts:\n{notes}\n\nQuestion: {item['question']}")]))
    return {"contexts": contexts, "answer": text_of(reply)}


def _deepeval_judge():
    from deepeval.models import DeepEvalBaseLLM

    from .graph import _busy_retry, _is_busy

    class LangChainJudge(DeepEvalBaseLLM):
        """DeepEval judge backed by any LangChain chat model (JUDGE_MODEL), with 429 backoff."""

        def __init__(self, llm):
            self.llm = llm
            super().__init__(llm.model)

        def load_model(self):
            return self.llm

        def generate(self, prompt: str, schema=None):
            if schema is not None:
                try:
                    out = _busy_retry("eval_judge", lambda: structured(self.llm, schema).invoke(prompt))
                    if out is not None:
                        return out
                except Exception as e:
                    if _is_busy(e):
                        raise                                # don't fire a second call into an exhausted quota
            return text_of(_busy_retry("eval_judge", lambda: self.llm.invoke(prompt)))

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return JUDGE_MODEL

    return LangChainJudge(_judge())


def _metrics(judge) -> dict:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
    from deepeval.test_case import SingleTurnParams

    common = {"model": judge, "async_mode": False, "include_reason": True}
    return {
        "faithfulness": FaithfulnessMetric(**common),          # claims in the answer supported by the contexts
        "answer_relevancy": AnswerRelevancyMetric(**common),   # answer statements relevant to the question
        "answer_correctness": GEval(                           # agreement with the reference answer
            name="Answer correctness", model=judge, async_mode=False,
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                               SingleTurnParams.EXPECTED_OUTPUT],
            evaluation_steps=prompt("EVAL_CORRECTNESS_STEPS").splitlines()),
    }


def _row_complete(row: dict) -> bool:
    """A generation row is complete only when the answer and all three DeepEval metric scores succeeded."""
    return "error" not in row and all(row.get(m) is not None for m in GENERATION_METRICS)


def _evaluate_one(item: dict, top_k: int, judge, prior: dict | None = None) -> dict:
    from deepeval.test_case import LLMTestCase

    row = {"qid": item["qid"], "type": item["type"], "question": item["question"]}
    if prior and "error" not in prior and "answer" in prior and "contexts" in prior:
        row["contexts"], row["answer"] = prior["contexts"], prior["answer"]
    else:
        try:
            row.update(_answer(item, top_k))
        except Exception as e:
            return {**row, "error": f"answer: {type(e).__name__}: {e}"}
    case = LLMTestCase(input=item["question"], actual_output=row["answer"],
                       expected_output=item["reference_answer"], retrieval_context=row["contexts"])
    for name, metric in _metrics(judge).items():               # fresh metric objects: they hold state
        if prior and prior.get(name) is not None:
            row[name] = prior[name]
            row[f"{name}_reason"] = prior.get(f"{name}_reason", "")
            continue
        try:
            metric.measure(case, _show_indicator=False)
            row[name] = metric.score
            row[f"{name}_reason"] = metric.reason
        except Exception as e:
            row[name] = None
            row[f"{name}_reason"] = f"error: {type(e).__name__}: {str(e)[:200]}"
    return row


def generation(args):
    golden = load_golden(args.golden)[: args.limit]
    NEIGHBORS["n"] = args.neighbors
    judge = _deepeval_judge()
    run = Path(args.resume) if args.resume else _run_dir("generation")
    partial = run / "per_query.jsonl"
    existing = load_golden(partial) if partial.exists() else []      # rows from an earlier attempt
    done_by_id = {r["qid"]: r for r in existing if _row_complete(r)}
    prior_by_id = {r["qid"]: r for r in existing if r["qid"] not in done_by_id}
    todo = [it for it in golden if it["qid"] not in done_by_id]
    if partial.exists() and len(done_by_id) != len(existing):        # drop incomplete rows before re-appending
        with partial.open("w", encoding="utf-8") as f:
            for r in done_by_id.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{run} | {len(done_by_id)} complete, {len(todo)} to go"
          + (f" ({len(prior_by_id)} retrying failed metrics)" if prior_by_id else ""))
    lock = threading.Lock()

    def evaluate_and_append(item):                    # each row is saved as soon as it's judged
        row = _evaluate_one(item, args.top_k, judge, prior=prior_by_id.get(item["qid"]))
        with lock, partial.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(args.workers) as ex:
        fresh = list(tqdm(ex.map(evaluate_and_append, todo),
                          total=len(todo), desc="answer + judge", dynamic_ncols=True))
    by_id = {**done_by_id, **{r["qid"]: r for r in fresh}}
    rows = [by_id[it["qid"]] for it in golden if it["qid"] in by_id]
    names = list(GENERATION_METRICS)
    summary = {}
    for g in ("all", "single", "multi_hop"):
        sub = [r for r in rows if g in ("all", r["type"])]
        summary[g] = {"n": len(sub)}
        for name in names:
            vals = [r[name] for r in sub if r.get(name) is not None]
            summary[g][name] = round(sum(vals) / len(vals), 3) if vals else None
            summary[g][f"{name}_pass_rate"] = round(sum(v >= 0.5 for v in vals) / len(vals), 3) if vals else None
    summary["errors"] = sum("error" in r or any(r.get(n) is None for n in names) for r in rows)

    print(
        f"\n{len(rows)} questions | top_k={args.top_k} | judge {JUDGE_MODEL}"
        f" | answers {MAIN_MODEL} | errors {summary['errors']}"
    )
    print(f"{'metric':<22}{'all':>10}{'1-hop':>10}{'multi-hop':>11}   (mean score, pass rate at 0.5)")
    for name in names:
        cells = [summary[g][name] for g in ("all", "single", "multi_hop")]
        rates = [summary[g][f"{name}_pass_rate"] for g in ("all", "single", "multi_hop")]
        print(f"{name:<22}" + "".join(f"{'-' if v is None else f'{v:.3f}':>10}" for v in cells)
              + "   pass " + " / ".join("-" if r is None else f"{r:.0%}" for r in rates))
    _save(run, rows, summary, vars(args))


# ---------------------------------------------------------------- pilot indexes (context headers A/B)

def _gold_paths(golden: list) -> list:
    paths = {e["path"] for it in golden for e in it["evidence"]}
    return sorted(p for p in paths if Path(p).exists())


def pilot(args):
    """Two small indexes over the SAME files (every file a golden question comes from), differing only in how
    chunks are embedded, so the retrieval eval compares like with like:
      notes_pilot_base  vectors copied from the main index (no API calls)
      notes_pilot_ctx   chunks re-embedded with context headers (1 summary call per file + 1 call per chunk)
    Resumable: files already in notes_pilot_ctx are skipped, so an interrupted run picks up where it stopped."""
    golden = load_golden(args.golden)
    paths = _gold_paths(golden)
    main_idx = store_chroma.notes_index("notes", contextual=False)
    base = store_chroma.notes_index("notes_pilot_base", contextual=False)
    ctx = store_chroma.notes_index("notes_pilot_ctx", contextual=True)

    have_base = set(base.indexed_files())
    for p in paths:                                   # copy, page by page (big books have >1000 chunks)
        if p in have_base:
            continue
        got = main_idx.collection().get(where={"path": p}, include=["embeddings", "documents", "metadatas"])
        for s in range(0, len(got["ids"]), 1000):
            base.collection().upsert(ids=got["ids"][s:s + 1000], embeddings=got["embeddings"][s:s + 1000],
                                     documents=got["documents"][s:s + 1000],
                                     metadatas=got["metadatas"][s:s + 1000])
    base_counts = {}
    for m in base.get_all(["metadatas"])["metadatas"]:
        base_counts[m["path"]] = base_counts.get(m["path"], 0) + 1
    print(f"{base.name}: {base.count():,} chunks from {len(base_counts)} files (copied, no API calls)")

    done = set(ctx.indexed_files())
    todo = [p for p in paths if p not in done]
    embed_reqs = sum(math.ceil(base_counts.get(p, 0) / max(config.EMBED_BATCH, 1)) for p in todo)
    n_reqs = len(todo) + embed_reqs
    print(f"{ctx.name}: {len(done)} files done, {len(todo)} to go: about {n_reqs:,} requests "
          f"(~{n_reqs / max(config.BATCH_RPS, 0.01) / 60:.0f} min at {config.BATCH_RPS}/s)")
    if args.dry_run:
        return
    from . import context
    for p in tqdm(todo, desc="pilot ctx index", dynamic_ncols=True):
        mtime = Path(p).stat().st_mtime
        context.FAILURES.clear()
        n = ctx.upsert_file(Path(p), mtime)
        if context.FAILURES:                          # embedded without its summary: not a fair comparison
            ctx.delete_paths([p])                     # so it is redone on the next run
            name, err = context.FAILURES[0]
            raise SystemExit(f"\nSTOPPED: the summary for {name} failed ({err[:200]}). Nothing is lost: "
                             "finished files are kept; run `evaluate pilot` again later to resume.")
        if n != base_counts.get(p, n):
            print(f"\nWARNING: {Path(p).name}: {n} chunks now vs {base_counts[p]} in the main index (file changed "
                  "since it was indexed?); its questions can't be compared fairly")
    print(f"{ctx.name}: {ctx.count():,} chunks")


# ---------------------------------------------------------------- router regression set

ROUTER_SET = EVAL_DIR / "router.jsonl"


def router_eval(args):
    """Labelled messages (evals/router.jsonl: history, message, expected route) through the real router.
    One fast model call per item, paced. Prints accuracy, a confusion table and every miss."""
    from langchain_core.messages import AIMessage

    from . import graph
    graph._notice = lambda message: None              # no stream writer outside a graph run
    items = [json.loads(line) for line in Path(args.set).read_text().splitlines() if line.strip()][: args.limit]
    print(f"{len(items)} router items: {len(items)} fast model calls at {config.BATCH_RPS}/s")

    def route(it):
        hist = [HumanMessage(t) if r == "user" else AIMessage(t) for r, t in it["history"]]
        brief = next((t for r, t in reversed(it["history"]) if r == "assistant"), None)
        state = {"messages": [*hist, HumanMessage(it["message"])], "topic": "natural gradient" if hist else "",
                 "brief": brief}
        return graph.router(state)["route"]
    with ThreadPoolExecutor(args.workers) as ex:
        got = list(tqdm(ex.map(route, items), total=len(items), desc="router", dynamic_ncols=True))
    rows = [{**it, "got": g, "ok": g == it["expected"]} for it, g in zip(items, got, strict=True)]
    routes = sorted({r["expected"] for r in rows} | {r["got"] for r in rows})
    print(f"\naccuracy {sum(r['ok'] for r in rows) / len(rows):.0%} ({sum(r['ok'] for r in rows)}/{len(rows)})")
    print("expected \\ got  " + "".join(f"{x:>10}" for x in routes))
    for e in routes:
        print(f"{e:<15}" + "".join(f"{sum(r['expected'] == e and r['got'] == x for r in rows):>10}" for x in routes))
    for r in rows:
        if not r["ok"]:
            print(f"  MISS {r['id']}: expected {r['expected']}, got {r['got']}: {r['message']!r}")
    summary = {"accuracy": round(sum(r["ok"] for r in rows) / len(rows), 3),
               "per_route": {e: round(sum(r["ok"] for r in rows if r["expected"] == e)
                                      / max(1, sum(r["expected"] == e for r in rows)), 3) for e in routes}}
    _save(_run_dir("router"), rows, summary, vars(args))
    if summary["accuracy"] < args.min_accuracy:
        raise SystemExit(f"router accuracy {summary['accuracy']:.0%} is below --min-accuracy {args.min_accuracy:.0%}")


# ---------------------------------------------------------------- brief audit

def audit_eval(args):
    """Audit the latest brief of every saved conversation (or --thread): one judge call each, paced."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    from . import audit
    from .config import CHECKPOINT_DB
    from .graph import build_graph
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    graph = build_graph(SqliteSaver(conn))
    threads = [args.thread] if args.thread else \
        [t for (t,) in conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()]
    todo = []
    for t in threads:
        values = graph.get_state({"configurable": {"thread_id": t}}).values
        if values.get("brief") and audit.findings_of(values).strip():
            todo.append((t, values))
    print(f"{len(todo)} briefs to audit: {len(todo)} judge calls at {config.BATCH_RPS}/s")
    rows = []
    for t, values in tqdm(todo, desc="audit", dynamic_ncols=True):
        try:
            res = audit.audit_brief(values["brief"], audit.findings_of(values))
        except Exception as e:
            print(f"  {t}: audit failed: {type(e).__name__}: {str(e)[:200]}")
            continue
        rows.append({"thread_id": t, "topic": values.get("topic"), **res})
        print(f"  {t}: {res['supported']}/{res['supported'] + res['unsupported']} claims supported")
        for c in res["claims"]:
            if c["verdict"] == "unsupported":
                print(f"     UNSUPPORTED [{c['source']}] {c['claim']} -- {c['evidence']}")
    scored = [r["score"] for r in rows if r["score"] is not None]
    summary = {"briefs": len(rows), "mean_supported": round(sum(scored) / len(scored), 3) if scored else None,
               "unsupported_claims": sum(r["unsupported"] for r in rows)}
    print(f"\n{summary}")
    _save(_run_dir("audit"), rows, summary, vars(args))


# ---------------------------------------------------------------- helpers + CLI

def _run_dir(kind: str) -> Path:
    d = EVAL_DIR / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(run: Path, rows: list, summary: dict, params: dict):
    with (run / "per_query.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run / "summary.json").write_text(json.dumps({"params": params, "summary": summary}, indent=2, default=str))
    print(f"\nsaved {run}/summary.json and per_query.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="create the golden question set")
    b.add_argument("--root", default=str(DOCS_DIR), help="sample files under this folder")
    b.add_argument("--n", type=int, default=100, help="number of questions")
    b.add_argument("--multi-hop", type=float, default=0.25, help="fraction of multi-hop questions")
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--out", default=str(GOLDEN))
    b.add_argument("--force", action="store_true", help="overwrite an existing golden set")
    for name, helptext in (("retrieval", "retrieval metrics"), ("generation", "DeepEval answer metrics")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--golden", default=str(GOLDEN))
        p.add_argument("--limit", type=int, default=None, help="only the first N questions")
    pl = sub.add_parser("pilot", help="build the two pilot indexes for the context-headers A/B test")
    pl.add_argument("--golden", default=str(GOLDEN))
    pl.add_argument("--dry-run", action="store_true", help="only print how many requests it would make")
    ro = sub.add_parser("router", help="router regression set (evals/router.jsonl)")
    ro.add_argument("--set", default=str(ROUTER_SET))
    ro.add_argument("--limit", type=int, default=None)
    ro.add_argument("--min-accuracy", type=float, default=0.0, help="exit with an error below this (e.g. 0.95)")
    au = sub.add_parser("audit", help="check saved briefs' claims against their findings")
    au.add_argument("--thread", default=None, help="only this conversation")
    for p in sub.choices.values():
        p.add_argument("--workers", type=int, default=WORKERS, help="parallel LLM / search calls")
    sub.choices["retrieval"].add_argument("--modes", default="rerank,hybrid,vector",
                                          help="comma list of: " + ", ".join(MODES)
                                               + " (multi = 2 extra rewordings per question)")
    sub.choices["retrieval"].add_argument("--index", default="main",
                                          help="main, pilot_base or pilot_ctx (see the pilot command)")
    sub.choices["generation"].add_argument("--top-k", type=int, default=5, help="passages given to the answerer")
    sub.choices["generation"].add_argument("--neighbors", type=int, default=config.NEIGHBOR_HITS,
                                           help="the best N passages also get the chunk before and after them")
    sub.choices["generation"].add_argument("--resume", default=None,
                                           help="run folder of an interrupted generation run: skip finished questions")
    args = ap.parse_args()
    setup_logging(app="evaluate")
    ratelimit.batch_mode()                       # long jobs: steady, low request rate
    {"build": build, "retrieval": retrieval, "generation": generation, "pilot": pilot, "router": router_eval,
     "audit": audit_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
