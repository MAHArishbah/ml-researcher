"""Ingestion as a LangGraph map-reduce:
discover -> plan -> index_file (one Send per new/changed file, parallel) -> cleanup.

Run from /mnt/e/AI_ML/Prac/researchAgent:
    python -m ml_researcher.ingest /mnt/e/AI_ML/Books "E:\\AI_ML\\Notes"
    python -m ml_researcher.ingest            # no argument -> LOCAL_DOCS_DIR from .env
    python -m ml_researcher.ingest --code     # your code -> the separate code index (CODE_DIRS from .env)
"""
import argparse
import contextlib
import logging
import operator
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from tqdm import tqdm
from typing_extensions import TypedDict

from . import codeindex, pdfworker, ratelimit, vectordb
from .config import CODE_DIRS, DOCS_DIR, FILE_WORKERS, HYBRID, VECTOR_BACKEND
from .logging_config import setup_logging
from .readers import WALK_THREADS, to_wsl_path, walk

log = logging.getLogger("ml_researcher.ingest")
STORE, WALK = vectordb, walk          # notes index by default; main() switches both for --code


class IngestState(TypedDict,total=False):
    roots: list                                   # folders to index (Linux paths)
    force: bool                                   # re-index every file, even unchanged ones
    files: list                                   # [{"path", "mtime"}] found on disk
    todo: list                                    # new or changed files
    skipped: int                                  # unchanged files
    gone: list                                    # indexed paths deleted from disk
    results: Annotated[list, operator.add]        # reducer: parallel workers append here
    removed: int

class FileTask(TypedDict):                        # payload of each Send
    path: str
    mtime: float

def discover(state: IngestState) -> dict:
    paths = [p for root in state["roots"] for p in WALK(Path(root))]
    with ThreadPoolExecutor(WALK_THREADS) as ex:         # one by one, 1,200 files on a Windows drive take ~4 s
        times = list(ex.map(_mtime, paths))
    return {"files": [{"path": str(p), "mtime": t} for p, t in zip(paths, times, strict=True) if t is not None]}

def _mtime(p: Path) -> float | None:
    try:
        return p.stat().st_mtime
    except OSError:                                      # deleted since it was listed, or unreadable
        return None

def _same_time(stored: float | None, now: float) -> bool:
    """Chroma can return a stored time with its last digit off (0.0000002 s), so == re-embeds some files every run."""
    return stored is not None and abs(stored - now) < 1e-5

def plan(state: IngestState) -> dict:
    known = STORE.indexed_files()
    force = state.get("force", False)
    todo = [f for f in state["files"] if force or not _same_time(known.get(f["path"]), f["mtime"])]
    todo.sort(key=lambda f: os.path.getsize(f["path"])) #index the shorter files first
    on_disk = {f["path"] for f in state["files"]}
    prefixes = tuple(r.rstrip(os.sep) + os.sep for r in state["roots"])
    gone = [p for p in known if p.startswith(prefixes) and p not in on_disk]
    return {"todo": todo, "skipped": len(state["files"]) - len(todo), "gone": gone}

def fan_out(state: IngestState):
    if not state["todo"]:
        return "cleanup"
    return [Send("index_file", {"path": f["path"], "mtime": f["mtime"]}) for f in state["todo"]]

def index_file(task: FileTask) -> dict:
    name, t0 = Path(task["path"]).name, time.monotonic()
    tqdm.write(f"  -> {name}")
    try:
        n = STORE.upsert_file(Path(task["path"]), task["mtime"])
        res = {"path": task["path"], "status": "ok" if n else "empty", "chunks": n}
    except Exception as e:
        res = {"path": task["path"], "status": "failed", "error": str(e)[:200]}
    log.info("ingest %s %s", res["status"], name, extra={"json_fields": {
        "event": "ingest_file", **res, "duration_ms": round((time.monotonic() - t0) * 1000)}})
    return {"results": [res]}

def cleanup(state: IngestState) -> dict:
    gone = state.get("gone", [])
    STORE.delete_paths(gone)
    return {"removed": len(gone)}

def build_ingest_graph():
    g = StateGraph(IngestState)
    g.add_node("discover", discover)
    g.add_node("plan", plan)
    g.add_node("index_file", index_file)
    g.add_node("cleanup", cleanup)
    g.add_edge(START, "discover")
    g.add_edge("discover", "plan")
    g.add_conditional_edges("plan", fan_out, ["index_file", "cleanup"])
    g.add_edge("index_file", "cleanup")           # runs once, after all Sends finish
    g.add_edge("cleanup", END)
    return g.compile()

def main():
    setup_logging(app="ingest")
    ratelimit.batch_mode()                       # long jobs: steady, low request rate
    pdfworker.use()                              # a PDF that never ends or crashes the reader fails alone
    ap = argparse.ArgumentParser(description="Recursively index PDF/Word/Markdown files.")
    ap.add_argument("folders", nargs="*", help="folders to index (Linux or Windows paths)")
    ap.add_argument("--code", action="store_true", help="index code into the separate code index")
    ap.add_argument("--force", action="store_true",
                    help="re-index every file, even unchanged ones (after a chunking/embedding change). "
                         "Each file is swapped in place, so search keeps working during the run")
    args = ap.parse_args()

    roots = []
    global STORE, WALK
    if args.code:
        STORE, WALK = codeindex, codeindex.walk
    for raw in args.folders or [str(d) for d in (CODE_DIRS if args.code else [DOCS_DIR])]:
        r = to_wsl_path(raw)
        if r.is_dir():
            roots.append(str(r))
        else:
            print(f"not a folder: {r}")
    if not roots:
        return
    print(f"backend: {VECTOR_BACKEND} | roots: {roots}")
    graph, bar, results = build_ingest_graph(), None, []
    try:
        for update in graph.stream({"roots": roots, "force": args.force}, {"max_concurrency": FILE_WORKERS},
                                   stream_mode="updates"):
            for node, out in update.items():
                if node == "discover":
                    counts = Counter(Path(f["path"]).suffix.lower() for f in out["files"])
                    print(f"found {len(out['files'])} files {dict(counts)}")
                elif node == "plan":
                    print(f"to index {len(out['todo'])} | unchanged {out['skipped']} | "
                          f"deleted on disk {len(out['gone'])}")
                    bar = tqdm(total=len(out["todo"]), desc="indexing", dynamic_ncols=True)
                elif node == "index_file":
                    r = out["results"][0]
                    results.append(r)
                    bar.update(1)
                    if r["status"] == "failed":
                        tqdm.write(f"  failed {Path(r['path']).name}: {r['error']}")
                elif node == "cleanup":
                    if bar:
                        bar.close()
                    print(f"removed {out['removed']} deleted files")
    finally:                                     # also on Ctrl-C: the files done so far are in the index
        STORE.mark_ingested()                    # once per run, so running apps refresh their keyword index

    with contextlib.suppress(Exception):         # refresh the saved keyword index without loading Chroma's HNSW
        if HYBRID and (kw := getattr(STORE, "keyword_index", None)) and STORE.count():
            kw()

    s = Counter(r["status"] for r in results)
    print(f"done: ok {s['ok']}, no text {s['empty']}, failed {s['failed']} | "
          f"items in {'code' if STORE is codeindex else 'notes'} index: {STORE.count()}")
if __name__ == "__main__":
    main()
