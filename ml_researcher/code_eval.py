"""Retrieval eval for code search: does it find the right function in your own projects?

  python -m ml_researcher.code_eval build                       evals/code_exact.jsonl, from the AST (no model calls)
  python -m ml_researcher.code_eval check                       do the hand-written labels still exist on disk?
  python -m ml_researcher.code_eval eval [--modes rerank,hybrid,live]

Three query types, reported separately:
  defined  "where is X defined"   generated; gold = every definition of X
  called   "where is X called"    generated; gold = every function that calls X, so recall counts too
  intent   "where do I ..."       written by hand in evals/code_intent.jsonl, with the answers that count as right

A label is "path :: symbol", not a chunk id, so re-indexing or re-chunking doesn't break the set. The queries name
your private projects, so the query files and each run's per_query.jsonl stay out of git (.gitignore).

Modes: vector, hybrid and rerank score search_my_code (the code index; the app uses rerank). live scores
find_in_my_code, which looks the name up in the files on disk, so it answers only the two exact query types.

Requests (eval, paced at BATCH_RPS): 1 embedding per query (cached across modes) and 1 Cohere call per query in the
rerank mode (paced at COHERE_RPM). live makes none.
"""
import argparse
import ast
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from . import codeindex, config, ratelimit, rerank, store_chroma, tools
from . import evaluate as ev
from .logging_config import setup_logging

EXACT = ev.EVAL_DIR / "code_exact.jsonl"
INTENT = ev.EVAL_DIR / "code_intent.jsonl"
TYPES = ("defined", "called", "intent")
TOP_K = 10
MAX_GOLD = {"defined": 3, "called": 10}      # names with more answers than this are too common to be a fair query
MIN_NAME = 5
COLUMNS = ("hit@1", "hit@5", "mrr", "recall@5", "recall@10", "recall@30")      # 30 = all that live search returns
_PART = re.compile(r" \(part \d+\)$")


# ---------------------------------------------------------------- query set

def _scan(src: str) -> tuple[list, list]:
    """([(name, symbol)] defined, [(name, symbol)] called) in one Python file. symbol is the enclosing top-level
    function, Class.method or <module>: the names codeindex gives its chunks."""
    defined, called = [], []

    def calls(node: ast.AST, symbol: str):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                name = getattr(sub.func, "id", None) or getattr(sub.func, "attr", None)
                if name:
                    called.append((name, symbol))

    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.parse(src).body:
        if isinstance(node, functions):
            defined.append((node.name, node.name))
            calls(node, node.name)
        elif isinstance(node, ast.ClassDef):
            defined.append((node.name, node.name))
            for sub in node.body:
                symbol = f"{node.name}.{sub.name}" if isinstance(sub, functions) else node.name
                if symbol != node.name:
                    defined.append((sub.name, symbol))
                calls(sub, symbol)
        else:
            calls(node, "<module>")
    return defined, called


def exact_queries(files: list, n_defined: int, n_called: int, seed: int) -> list:
    """Queries for names defined in `files` [(rel_path, source)], spread evenly over the projects (first folder)."""
    gold = {"defined": defaultdict(set), "called": defaultdict(set)}
    project = {}
    for rel, src in files:
        try:
            defined, called = _scan(src)
        except (SyntaxError, ValueError):
            continue
        for kind, found in (("defined", defined), ("called", called)):
            for name, symbol in found:
                gold[kind][name].add(f"{rel} :: {symbol}")
        for name, _ in defined:
            project.setdefault(name, rel.split("/")[0])
    rng, out = random.Random(seed), []
    for kind, n in (("defined", n_defined), ("called", n_called)):
        by_project = defaultdict(list)
        for name in sorted(project):
            if len(name) >= MIN_NAME and not name.startswith(("__", "test_")) \
                    and 1 <= len(gold[kind].get(name, ())) <= MAX_GOLD[kind]:
                by_project[project[name]].append(name)
        for names in by_project.values():
            rng.shuffle(names)
        picked = []
        while len(picked) < n and any(by_project.values()):          # one name per project per round
            picked += [names.pop() for _, names in sorted(by_project.items()) if names]
        out += [{"qid": f"{kind[0]}{i:03d}", "type": kind, "name": name, "query": f"where is {name} {kind}",
                 "gold": sorted(gold[kind][name])} for i, name in enumerate(picked[:n], 1)]
    return out


def build(args):
    if EXACT.exists() and not args.force:
        raise SystemExit(f"{EXACT} exists; pass --force to overwrite (scores of different sets don't compare)")
    # only files whose indexed version is the one on disk: this measures ranking, not how fresh the index is
    files = [(codeindex._rel(p), p.read_text(encoding="utf-8", errors="ignore"))
             for p in map(Path, _fresh_files()) if p.suffix.lower() == ".py"]
    rows = exact_queries(sorted(files), args.defined, args.called, args.seed)
    EXACT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} exact queries from {len(files)} Python files to {EXACT}")


def _fresh_files() -> list:
    def same(path: str, mtime: float) -> bool:
        try:
            return Path(path).stat().st_mtime == mtime
        except OSError:
            return False
    return [path for path, mtime in codeindex.indexed_files().items() if same(path, mtime)]


def load_queries() -> list:
    return [r for path in (EXACT, INTENT) if path.exists() for r in ev.load_golden(path)]


def check(args):
    """List intent labels whose symbol is no longer in the index (renamed or moved since the label was written)."""
    known = {f"{m['rel_path']} :: {_PART.sub('', m['symbol'])}"
             for m in codeindex.CODE.get_all(["metadatas"])["metadatas"]}
    missing = [(r["qid"], g) for r in load_queries() if r["type"] == "intent" for g in r["gold"]
               if g not in known and g.rpartition(".")[0] not in known]          # methods of a class kept whole
    for qid, g in missing:
        print(f"  {qid}: not in the index: {g}")
    print(f"{len(missing)} missing label(s)")


# ---------------------------------------------------------------- scoring

def finds(hit: dict, label: str, row: dict) -> bool:
    """True if this hit answers the label. A chunk holding a whole class counts for its methods; for the exact
    queries the hit must also show the definition or the call, since a long unit is split into parts."""
    path, _, symbol = label.partition(" :: ")
    got = _PART.sub("", hit.get("symbol") or "")
    if hit.get("rel_path") != path:
        return False
    if row["type"] == "intent":
        return got == symbol or symbol.startswith(f"{got}.") or got.startswith(f"{symbol}.")
    name = re.escape(row["name"])
    shows = rf"\b(?:def|class)\s+{name}\b" if row["type"] == "defined" else rf"(?<!def )(?<!class )\b{name}\s*\("
    return (got == symbol or symbol.startswith(f"{got}.")) and bool(re.search(shows, hit["text"]))


def score(hits: list, row: dict) -> dict:
    ranks = [next((n for n, h in enumerate(hits, 1) if finds(h, label, row)), None) for label in row["gold"]]
    found = [r for r in ranks if r]
    first = min(found, default=None)
    out = {"hit@1": float(first == 1), "hit@5": float(bool(first) and first <= 5), "mrr": 1 / first if first else 0.0}
    if row["type"] == "called":                  # the other types need one right answer, call sites need all
        out |= {f"recall@{k}": sum(r <= k for r in found) / len(ranks) for k in (5, 10, 30)}
    return out


def _search(row: dict, mode: str) -> list:
    if mode == LIVE:
        out = tools.find_in_my_code(row["name"])
        if out["status"] != "ok":
            raise SystemExit(f"find_in_my_code failed: {out['message']}")
        return out["hits"]
    hybrid, use_rerank, _ = ev.MODES[mode]
    store_chroma.HYBRID, store_chroma.RERANK = hybrid, use_rerank        # search() reads these per call
    try:
        return codeindex.search(row["query"], TOP_K)
    finally:
        store_chroma.HYBRID, store_chroma.RERANK = config.HYBRID, config.RERANK


def evaluate(args):
    rows = load_queries()[: args.limit]
    if not rows:
        raise SystemExit(f"no queries: run `python -m ml_researcher.code_eval build` and write {INTENT}")
    modes = args.modes.split(",")
    if unknown := [m for m in modes if m not in MODES]:
        raise SystemExit(f"unknown mode(s) {unknown}; use: {', '.join(MODES)}")
    ratelimit.batch_mode()
    reranked = sum(ev.MODES[m][1] for m in modes if m != LIVE)
    embedded = len(rows) if modes != [LIVE] else 0
    print(f"{len(rows)} queries | modes {modes} | {embedded} query embeddings at {config.BATCH_RPS}/s, "
          f"{len(rows) * reranked} Cohere calls at {config.COHERE_RPM}/min")
    rerank.rerank = ev._counting_rerank
    run, out, summary = ev._run_dir("code"), [], {}
    for mode in modes:
        scored, failures, t0 = defaultdict(list), ev._rerank_failures(), time.monotonic()
        todo = [r for r in rows if mode != LIVE or r["type"] != "intent"]       # no exact name to look up
        for row in tqdm(todo, desc=mode, dynamic_ncols=True):        # one at a time, like the paced calls it makes
            hits = _search(row, mode)
            s = score(hits, row)
            scored[row["type"]].append(s)
            out.append({"qid": row["qid"], "type": row["type"], "mode": mode, "query": row["query"], **s,
                        "retrieved": [f"{h.get('rel_path')} :: {h.get('symbol')}" for h in hits]})
        if failed := ev._rerank_failures() - failures:
            print(f"WARNING: {failed} rerank call(s) failed in mode {mode}; those queries used the fused order")
        summary[mode] = {"seconds": round(time.monotonic() - t0, 1), "rerank_failures": failed,
                         **{t: {"n": len(scored[t]), **{k: round(v, 3) for k, v in ev._mean(scored[t]).items()}}
                            for t in TYPES if scored[t]}}
    for t in TYPES:
        if any(t in summary[m] for m in modes):
            n = max(summary[m][t]["n"] for m in modes if t in summary[m])
            print(f"\n{t} (n={n})\n{'mode':<10}" + "".join(f"{c:>11}" for c in COLUMNS))
            for m in (m for m in modes if t in summary[m]):
                print(f"{m:<10}" + "".join(f"{summary[m][t][c]:>11.3f}" if c in summary[m][t] else f"{'-':>11}"
                                           for c in COLUMNS))
    ev._save(run, out, summary, {"cmd": "code_eval", "index": codeindex.CODE.name, "modes": modes,
                                 "queries": len(rows)})


LIVE = "live"
MODES = [*(m for m, (_, _, rewrites) in ev.MODES.items() if not rewrites), LIVE]   # code search has no query rewrites


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the exact queries (no model calls)")
    b.add_argument("--defined", type=int, default=40)
    b.add_argument("--called", type=int, default=30)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--force", action="store_true", help="overwrite the existing exact queries")
    sub.add_parser("check", help="list intent labels that are no longer in the index")
    e = sub.add_parser("eval", help="score search modes")
    e.add_argument("--modes", default="rerank,hybrid,live", help="comma list of: " + ", ".join(MODES))
    e.add_argument("--limit", type=int, default=None, help="only the first N queries")
    args = ap.parse_args()
    setup_logging(app="code_eval")
    {"build": build, "check": check, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
