"""Safe read-only GitHub repo -> past-paper backlog discovery & staged new-target import wizard.

Security invariants:
  - Never clones repositories, never runs git hooks / setup.py / pip, and never executes repo code on the host.
  - Accepts only strict `owner/repo` or `https://github.com/owner/repo` inputs (arbitrary URLs refused).
  - Reads `README.md` + up to 2 architecture `.py` files via `tools.github_read_file` (secret-redacted).
  - If the repo matches an existing target -> suggests verified past arXiv papers for its `backlog.txt`.
  - If the repo does NOT match any existing target -> drafts a staged target into
    `~/.ml_researcher/lab_staged_targets/<id>/` using ONLY our audited, immutable built-in harness templates
    (never LLM-generated `train.py` host I/O!), AST-validated `model.py`, and verified `backlog.txt`.
    Staged targets are NEVER executed by nightly runs until explicitly reviewed, hash-pinned (`harness_sha256`
    + `data_sha256`), and approved into `~/.ml_researcher/lab_targets/<id>/`.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlparse

import arxiv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from . import graph as g
from . import guards, lab, lab_sandbox, lab_targets, tools
from .config import private_dir
from .llm import MAIN_LLM, structured
from .prompts import prompt

log = logging.getLogger("ml_researcher.lab_backlog")

_GH_SLUG = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_ARCH_NAME_BOOST = (
    "model", "transformer", "attention", "gpt", "vit", "backbone", "block",
    "encoder", "decoder", "net", "arch", "layer", "resnet", "conv", "mamba", "ssm", "mixer",
)
_ARCH_NAME_PENALTY = ("test", "setup", "train", "eval", "data", "dataset", "utils", "config", "cli", "demo", "plot")

_TABULAR_HARNESS_TEMPLATE = '''"""Immutable tabular/vector .npz CPU harness for Nightly Lab A/B runs.

Executed inside a Bubblewrap (bwrap) kernel sandbox with no network and read-only /work.
Writes only /out/smoke.json or /out/metrics.json. Never edited by the LLM.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as _F

_CROSS_ENTROPY = _F.cross_entropy
MAX_FSIZE_BYTES = 64 * 1024 * 1024


def _apply_limits(max_mem_mb: int, threads: int) -> None:
    torch.set_num_threads(max(1, threads))
    limits = [
        (resource.RLIMIT_AS, int(max_mem_mb) * 1024 * 1024),
        (resource.RLIMIT_FSIZE, MAX_FSIZE_BYTES),
    ]
    if hasattr(resource, "RLIMIT_NPROC"):
        limits.append((resource.RLIMIT_NPROC, 64))
    for lim, value in limits:
        try:
            _soft, hard = resource.getrlimit(lim)
            eff = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(lim, (eff, eff))
        except (OSError, ValueError):
            pass


def _param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _run_smoke(args: argparse.Namespace) -> dict:
    from model import Model, ModelConfig

    checks = {c.strip() for c in (args.smoke_checks or "").split(",") if c.strip()}
    torch.manual_seed(args.seed)
    cfg = ModelConfig(in_features=args.in_features, num_classes=args.num_classes)
    model = Model(cfg)
    n_params = _param_count(model)
    if (not checks or "param_range" in checks) and (n_params < args.param_min or n_params > args.param_max):
        raise ValueError(f"parameter count {n_params:,} outside allowed [{args.param_min:,}, {args.param_max:,}] range")

    model.eval()
    x = torch.randn(4, args.in_features)
    with torch.no_grad():
        logits, _ = model(x)
    if (not checks or "output_shape" in checks) and tuple(logits.shape) != (4, args.num_classes):
        raise ValueError(f"unexpected output shape {tuple(logits.shape)}, expected (4, {args.num_classes})")
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite logits in eval forward pass")

    grads_ok = 0
    init_loss = 0.0
    if not checks or "grad_flows" in checks:
        model.train()
        y = torch.randint(0, args.num_classes, (4,))
        _logits, loss = model(x, y)
        if loss is None or not torch.isfinite(loss).all():
            raise ValueError(f"non-finite or None training loss: {loss}")
        init_loss = round(float(loss.item()), 5)
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise ValueError(f"non-finite gradient in parameter {name}")
                grads_ok += 1
        if grads_ok == 0:
            raise ValueError("no parameter received gradients after backward()")

    return {"ok": True, "n_params": n_params, "init_loss": init_loss, "grads_checked": grads_ok}


@torch.no_grad()
def _eval_metrics(model: torch.nn.Module, x_val: torch.Tensor, y_val: torch.Tensor) -> tuple[float, float]:
    model.eval()
    logits, _ = model(x_val, None)
    loss = float(_CROSS_ENTROPY(logits, y_val).item())
    acc = 100.0 * float((logits.argmax(dim=-1) == y_val).float().mean().item())
    model.train()
    return acc, loss


def _run_train(args: argparse.Namespace) -> dict:
    from model import Model, ModelConfig

    with np.load(Path(args.data)) as d:
        x_tr = d["x_train"].astype(np.float32)
        y_tr = d["y_train"].astype(np.int64)
        x_va = d["x_val"].astype(np.float32)
        y_va = d["y_val"].astype(np.int64)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    in_features = int(x_tr.shape[1])
    num_classes = int(max(int(y_tr.max()), int(y_va.max())) + 1)
    cfg = ModelConfig(in_features=in_features, num_classes=num_classes)
    model = Model(cfg)
    n_params = _param_count(model)

    x_val_t = torch.from_numpy(x_va)
    y_val_t = torch.from_numpy(y_va)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    curve: list[dict] = []
    t0 = time.monotonic()
    diverged = False
    best_acc, best_loss, last_train_loss = 0.0, float("inf"), float("nan")
    acc0, loss0 = _eval_metrics(model, x_val_t, y_val_t)
    curve.append({
        "step": 0, "train_loss": round(loss0, 5), "val_loss": round(loss0, 5),
        "val_acc": round(acc0, 3), "elapsed_s": 0.0,
    })

    model.train()
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(y_tr), size=args.batch_size)
        xb, yb = torch.from_numpy(x_tr[idx]), torch.from_numpy(y_tr[idx])
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(xb, yb)
        if loss is None or not torch.isfinite(loss).all():
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_train_loss = float(loss.item())

        if step % args.eval_interval == 0 or step == args.steps:
            val_acc, val_loss = _eval_metrics(model, x_val_t, y_val_t)
            if not math.isfinite(val_loss):
                diverged = True
                break
            best_acc = max(best_acc, val_acc)
            best_loss = min(best_loss, val_loss)
            curve.append({
                "step": step, "train_loss": round(last_train_loss, 5),
                "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 3),
                "elapsed_s": round(time.monotonic() - t0, 2),
            })

    wall_s = max(1e-3, time.monotonic() - t0)
    final_acc = curve[-1]["val_acc"] if curve else 0.0
    final_loss = curve[-1]["val_loss"] if curve else float("inf")
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    steps_done = curve[-1]["step"] if curve else 0
    return {
        "ok": not diverged, "status": "diverged" if diverged else "ok",
        "n_params": n_params, "num_classes": num_classes, "steps": steps_done,
        "target_steps": args.steps, "wall_s": round(wall_s, 2),
        "samples_per_sec": round((steps_done * args.batch_size) / wall_s, 1),
        "final_train_loss": round(last_train_loss, 5) if math.isfinite(last_train_loss) else None,
        "final_val_loss": round(final_loss, 5) if math.isfinite(final_loss) else None,
        "best_val_loss": round(best_loss, 5) if math.isfinite(best_loss) else None,
        "final_val_acc": round(final_acc, 3), "best_val_acc": round(best_acc, 3),
        "peak_rss_mb": peak_rss_mb, "seed": args.seed, "curve": curve,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "train"), required=True)
    ap.add_argument("--data", default="data/dataset.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-interval", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--in-features", type=int, default=32)
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-mem-mb", type=int, default=3500)
    ap.add_argument("--smoke-checks", default="output_shape,grad_flows,param_range")
    ap.add_argument("--param-min", type=int, default=10_000)
    ap.add_argument("--param-max", type=int, default=10_000_000)
    args = ap.parse_args()

    _apply_limits(args.max_mem_mb, args.threads)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = _run_smoke(args) if args.mode == "smoke" else _run_train(args)
    except Exception as e:
        res = {"ok": False, "status": "error", "error": f"{type(e).__name__}: {e}"}
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if not res.get("ok"):
        print(res.get("error", "failed"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


class RepoFingerprint(BaseModel):
    matched_target_id: str = Field(
        default="",
        description="exact existing target ID if the repo matches it, or '' if a new target is needed",
    )
    match_reason: str = Field(default="", description="1 sentence explaining match or mismatch")
    model_family: str = Field(description="concise name of the model architecture family")
    task_family: str = Field(
        default="image_classification",
        description="closest supervised benchmark harness: image_classification | causal_lm | tabular",
    )
    suggested_target_id: str = Field(default="", description="snake_case target ID if unmatched")
    suggested_target_name: str = Field(default="", description="human display name if unmatched")
    existing_components: list[str] = Field(
        default_factory=list,
        description="architectural mechanisms already implemented in the repo",
    )
    scout_categories: list[str] = Field(default_factory=list, description="1-2 arXiv categories")
    title_reject_terms: list[str] = Field(default_factory=list, description="off-domain title reject terms")
    search_queries: list[str] = Field(
        default_factory=list,
        description="3-5 focused academic search queries for past architecture upgrade papers",
    )


class BacklogPick(BaseModel):
    arxiv_id: str = Field(description="exact arXiv ID from <candidates>, e.g. 2103.17239")
    short_name: str = Field(description="short 2-5 word label for backlog.txt comment, e.g. CaiT LayerScale")
    why_relevant: str = Field(description="1 sentence explaining what this paper upgrades over the current model")


class BacklogSuggestions(BaseModel):
    picks: list[BacklogPick] = Field(default_factory=list)


def parse_github_repo(raw: str) -> str:
    """Strictly parse `owner/repo` or `https://github.com/owner/repo[.git][/...]` -> `owner/repo`.
    Refuses non-GitHub URLs, `http://`, SSH URLs, and path traversal."""
    s = (raw or "").strip()
    if not s:
        return ""
    if "://" in s:
        u = urlparse(s)
        if u.scheme.lower() != "https" or (u.hostname or "").lower() not in ("github.com", "www.github.com"):
            raise ValueError("Only https://github.com/<owner>/<repo> links (or owner/repo slugs) are allowed.")
        parts = [p for p in u.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError("GitHub URL must include both owner and repository name.")
        owner, repo = parts[0], parts[1]
    else:
        if s.startswith(("git@", "ssh:", "http:", "/", ".")):
            raise ValueError("Use https://github.com/<owner>/<repo> or an owner/repo slug.")
        parts = [p for p in s.split("/") if p]
        if len(parts) != 2:
            raise ValueError("Expected 'owner/repo' or 'https://github.com/owner/repo'.")
        owner, repo = parts[0], parts[1]

    if repo.endswith(".git"):
        repo = repo[:-4]
    slug = f"{owner}/{repo}"
    if ".." in slug or not _GH_SLUG.match(slug):
        raise ValueError(f"Invalid GitHub repository slug: '{raw}'")
    return slug


def _rank_arch_py_path(path: str) -> float:
    low = path.lower().replace("\\", "/")
    parts = [p for p in low.split("/") if p]
    fname = parts[-1] if parts else ""
    if (
        not fname.endswith(".py")
        or fname in ("__init__.py", "setup.py", "conftest.py")
        or fname.startswith("test_")
        or fname.endswith("_test.py")
        or any(p in ("test", "tests", "scripts", "examples", "docs") for p in parts[:-1])
    ):
        return -100.0
    score = 0.0
    if fname.startswith("_"):
        score -= 4.0
    for kw in _ARCH_NAME_BOOST:
        if kw in fname:
            score += 3.0
        elif kw in low:
            score += 1.0
    for bad in _ARCH_NAME_PENALTY:
        if bad in fname:
            score -= 3.5
        elif bad in low:
            score -= 1.5
    score -= 0.3 * low.count("/")
    return score


def _pick_repo_arch_files(repo_slug: str, max_files: int = 2) -> list[str]:
    """Find up to `max_files` likely PyTorch architecture `.py` files in `repo_slug` without cloning."""
    candidates: set[str] = set()
    cs = tools.github_code_search("nn.Module language:python", repo=repo_slug, max_results=6)
    if cs.get("status") == "ok":
        for hit in cs.get("files") or []:
            p = str(hit.get("path") or "").strip()
            if p.endswith(".py"):
                candidates.add(p)

    top = tools.github_list_files(repo_slug, "")
    if top.get("status") == "ok":
        for entry in top.get("files") or []:
            p = str(entry.get("path") or "").strip()
            if p.endswith(".py"):
                candidates.add(p)
        for d in top.get("dirs") or []:
            dpath = str(d.get("path") or "").strip()
            if dpath.lower() in ("model", "models", "src", "arch", "core", "nanogpt"):
                sub = tools.github_list_files(repo_slug, dpath)
                if sub.get("status") == "ok":
                    for sub_e in sub.get("files") or []:
                        sp = str(sub_e.get("path") or "").strip()
                        if sp.endswith(".py"):
                            candidates.add(sp)

    ranked = sorted(candidates, key=_rank_arch_py_path, reverse=True)
    return [p for p in ranked if _rank_arch_py_path(p) > -5.0][:max_files]


def inspect_repo_architecture(
    repo: str = "",
    target: lab_targets.LabTarget | None = None,
) -> dict:
    """Read-only inspection of either a GitHub repo (`README.md` + core `.py` files via `github_read_file`)
    or a built-in target's own `model.py` when `repo` is empty."""
    slug = parse_github_repo(repo)
    if not slug:
        tgt = target or lab_targets.load_target()
        src = tgt.model_path.read_text(encoding="utf-8")[:14_000]
        return {
            "source_label": f"target:{tgt.id}",
            "repo_slug": "",
            "files_read": [f"{tgt.id}/{tgt.editable_files[0]}"],
            "context_text": f"[FILE: {tgt.editable_files[0]}]\n{src}",
        }

    chunks: list[str] = []
    files_read: list[str] = []

    readme = tools.github_read_file(slug, "README.md")
    if readme.get("status") == "ok" and readme.get("content"):
        files_read.append("README.md")
        chunks.append(f"[FILE: README.md]\n{readme['content'][:4000]}")

    for py_path in _pick_repo_arch_files(slug, max_files=2):
        res = tools.github_read_file(slug, py_path)
        if res.get("status") == "ok" and res.get("content"):
            files_read.append(py_path)
            chunks.append(f"[FILE: {py_path}]\n{res['content'][:7000]}")

    if not chunks:
        raise ValueError(
            f"Could not read README.md or Python architecture files from GitHub repo '{slug}'."
        )
    return {
        "source_label": f"https://github.com/{slug}",
        "repo_slug": slug,
        "files_read": files_read,
        "context_text": "\n\n".join(chunks)[:18_000],
    }


def _enrich_with_arxiv_categories(candidates: dict[str, dict]) -> None:
    """Batch-fetch arXiv `primary_category` and `categories` in ONE paced API call."""
    ids = list(candidates.keys())[:16]
    if not ids:
        return
    try:
        results = lab._arxiv_results_with_backoff(arxiv.Search(id_list=ids))
        for r in results:
            parsed = tools._parse_arxiv_id(r.entry_id)
            if not parsed:
                continue
            aid = parsed[1]
            if aid not in candidates:
                continue
            pcat = getattr(r, "primary_category", "") or ""
            cats = [str(c).strip() for c in (getattr(r, "categories", None) or []) if str(c).strip()]
            if pcat and pcat not in cats:
                cats.insert(0, pcat)
            candidates[aid]["primary_category"] = pcat
            candidates[aid]["categories"] = cats
            if not candidates[aid].get("abstract") and getattr(r, "summary", None):
                candidates[aid]["abstract"] = r.summary.strip()[:1200]
    except Exception as e:
        log.warning("batched arXiv enrichment failed (continuing with S2 metadata): %s", e)


_SAFE_FP_CHARS = re.compile(r"[^A-Za-z0-9 ._/\-]+")


def _clean_fp_label(text: str, max_len: int, default: str = "") -> str:
    s = _SAFE_FP_CHARS.sub(" ", str(text or ""))
    s = " ".join(s.split()).strip()[:max_len]
    return s or default


def _fingerprint_repo(inspected: dict, existing_targets: list[lab_targets.LabTarget]) -> RepoFingerprint:
    ctx_text = inspected["context_text"].replace("</", "&lt;/")
    if hits := guards.suspicious(inspected["context_text"]):
        log.warning("suspicious phrases in inspected repo %s: %s", inspected["source_label"], hits[:5])

    targets_listing = "\n".join(
        f"- {t.id} ({t.name}): {t.description}" for t in existing_targets
    )
    fp = g._busy_retry(
        "lab_backlog_fp",
        lambda: structured(MAIN_LLM, RepoFingerprint).invoke([
            SystemMessage(prompt("LAB_REPO_FINGERPRINT")),
            HumanMessage(
                f"<existing_targets>\n{targets_listing}\n</existing_targets>\n\n"
                f"SOURCE: {inspected['source_label']}\n\n"
                f"<repo_code>\n{ctx_text}\n</repo_code>"
            ),
        ]),
    )
    # Sanitize untrusted LLM-extracted labels before they ever enter privileged SystemMessages or lab_target.toml
    fp.model_family = _clean_fp_label(fp.model_family, 50, default="PyTorch model")
    fp.existing_components = [
        c for raw_c in (fp.existing_components or [])[:12]
        if (c := _clean_fp_label(raw_c, 40))
    ]
    return fp


def _curate_papers_for_spec(
    queries: list[str],
    existing_components: list[str],
    target_description: str,
    shortlist_rules: str,
    filter_target: lab_targets.LabTarget,
    excluded_ids: set[str],
    limit: int,
) -> list[dict]:
    cap = min(max(int(limit), 1), 12)
    raw_cands: dict[str, dict] = {}
    for q in [x.strip() for x in (queries or []) if x.strip()][:5]:
        res = tools.find_canonical_paper(q, max_results=6)
        if res.get("status") != "ok":
            continue
        for p in res.get("papers") or []:
            aid = str(p.get("arxiv_id") or "").strip()
            if not aid or aid in excluded_ids or aid in raw_cands:
                continue
            raw_cands[aid] = {
                "arxiv_id": aid,
                "title": str(p.get("title") or "").strip(),
                "url": f"https://arxiv.org/abs/{aid}",
                "year": p.get("year"),
                "citations": int(p.get("citations") or 0),
                "abstract": str(p.get("abstract") or "")[:1200],
                "primary_category": "",
                "categories": [],
            }

    top_ranked = sorted(raw_cands.values(), key=lambda c: c["citations"], reverse=True)[:16]
    top_map = {c["arxiv_id"]: c for c in top_ranked}
    _enrich_with_arxiv_categories(top_map)

    surviving: list[dict] = []
    for c in top_ranked:
        ok_pre, _ = lab_targets.pre_filter_candidate(c, filter_target)
        if ok_pre:
            surviving.append(c)
    if not surviving:
        return []

    listing = "\n\n".join(
        f"[{c['arxiv_id']}] ({c.get('year') or '?'}, {c['citations']} cites, "
        f"cats={','.join(c.get('categories') or []) or '?'}) {c['title']} ({c['url']})\n"
        f"Abstract: {c['abstract']}"
        for c in surviving
    )
    if hits := guards.suspicious(listing):
        log.warning("suspicious phrases in candidate abstracts: %s", hits[:5])

    curated: BacklogSuggestions = g._busy_retry(
        "lab_backlog_curate",
        lambda: structured(MAIN_LLM, BacklogSuggestions).invoke([
            SystemMessage(prompt(
                "LAB_BACKLOG_CURATE",
                limit=cap,
                target_description=target_description,
                existing_components=", ".join(existing_components) or "(none listed)",
                shortlist_rules=shortlist_rules,
            )),
            HumanMessage(f"<candidates>\n{listing}\n</candidates>"),
        ]),
    )

    suggestions: list[dict] = []
    picked_ids: set[str] = set()
    for pick in (curated.picks or [])[:cap]:
        parsed = tools._parse_arxiv_id(pick.arxiv_id)
        aid = parsed[1] if parsed else pick.arxiv_id.strip()
        if aid not in top_map or aid in picked_ids:
            continue
        picked_ids.add(aid)
        meta = top_map[aid]
        suggestions.append({
            **meta,
            "short_name": " ".join(pick.short_name.split())[:60] or meta["title"][:45],
            "why_relevant": " ".join(pick.why_relevant.split())[:240],
        })
    return suggestions


def discover_past_papers(
    target: lab_targets.LabTarget,
    conn: sqlite3.Connection,
    repo: str = "",
    limit: int = 8,
) -> dict:
    """Inspect a GitHub repo (or the target's own baseline) and return verified past arXiv papers to add
    to `target`'s backlog, excluding papers already in `backlog.txt` or `lab_seen_papers`."""
    inspected = inspect_repo_architecture(repo=repo, target=target)
    fp = _fingerprint_repo(inspected, [target])
    excluded = set(lab_targets.load_backlog(target)) | lab.seen_arxiv_ids(conn, target.id)
    suggestions = _curate_papers_for_spec(
        queries=fp.search_queries,
        existing_components=fp.existing_components,
        target_description=target.description,
        shortlist_rules=target.shortlist_rules,
        filter_target=target,
        excluded_ids=excluded,
        limit=limit,
    )
    return {
        **inspected,
        "mode": "matched",
        "matched_target_id": target.id,
        "match_reason": fp.match_reason,
        "model_family": fp.model_family,
        "existing_components": fp.existing_components,
        "queries": [q.strip() for q in (fp.search_queries or []) if q.strip()][:5],
        "suggestions": suggestions,
    }


# ------------------------------------------------------------------ Option A: Staged new-target import wizard

_ARXIV_CAT_RE = re.compile(
    r"^(?:(?:cs|stat|math|eess|physics|q-bio|q-fin|econ|astro-ph|cond-mat|nlin)\.[A-Za-z-]{2,}"
    r"|quant-ph|hep-(?:th|ph|lat|ex)|gr-qc|nucl-(?:th|ex)|math-ph)$"
)


def _sanitize_scout_categories(raw_cats: list[str] | None, fallback: list[str]) -> list[str]:
    """Keep only valid arXiv category codes (e.g. `cs.CV`, `cs.LG`, `stat.ML`); fall back to `fallback`."""
    valid = [c.strip() for c in (raw_cats or []) if isinstance(c, str) and _ARXIV_CAT_RE.fullmatch(c.strip())]
    deduped = list(dict.fromkeys(valid))
    return deduped or list(fallback)


def _safe_target_id(raw: str, fallback: str = "custom_target") -> str:
    clean = re.sub(r"[^a-z0-9_]+", "_", (raw or "").lower()).strip("_")
    clean = clean[:32].strip("_")
    if not clean or not clean[0].isalnum():
        clean = fallback
    builtin_ids = {t.id for t in lab_targets.list_targets(include_user=False)}
    if clean in builtin_ids:
        clean = f"{clean[:24]}_custom"
    return clean


def _unique_staged_id(base_id: str, staged_root: Path) -> str:
    """Avoid silently overwriting an existing pending draft in `staged_root` by appending `_2`, `_3`, ..."""
    if not (staged_root / base_id).exists():
        return base_id
    builtin_ids = {t.id for t in lab_targets.list_targets(include_user=False)}
    stem = base_id[:28].rstrip("_") or "custom_target"
    idx = 2
    while True:
        cand = f"{stem}_{idx}"
        if cand not in builtin_ids and not (staged_root / cand).exists():
            return cand
        idx += 1


def _harness_for_task_family(task_family: str) -> tuple[str, dict]:
    """Return `(audited_harness_source, preset_manifest_defaults)` for a supported supervised task family.
    Never uses LLM-generated code for `train.py`."""
    tf = (task_family or "").strip().lower()
    if tf == "causal_lm":
        gpt = lab_targets.load_target("nanogpt_shakespeare")
        src = gpt.harness_path.read_text(encoding="utf-8").replace(
            "from model import GPT, GPTConfig",
            "from model import Model as GPT, ModelConfig as GPTConfig",
        )
        return src, {
            "data": "~/.ml_researcher/lab_repo/data/shakespeare_input.txt",
            "data_env": "",
            "data_mount_name": gpt.data_mount_name,
            "data_sha256": gpt.data_sha256,
            "metric": "val_loss",
            "metric_key": "final_val_loss",
            "metric_label": "Val Loss",
            "throughput_key": "tokens_per_sec",
            "throughput_label": "tok/s",
            "direction": "lower",
            "win_threshold": 0.01,
            "min_t_stat": 2.5,
            "seeds": 1,
            "default_steps": 300,
            "default_eval_interval": 50,
            "default_batch_size": 16,
            "smoke_checks": ["causality", "logits_shape", "grad_flows", "param_range"],
            "required_classes": ["ModelConfig", "Model"],
            "param_range": [50000, 25000000],
            "allowed_metric_keys": [
                "final_val_loss", "best_val_loss", "final_bpb", "tokens_per_sec", "total_tokens", "vocab_size"
            ],
            "harness_args": {"block_size": 128},
            "contract": (
                "- Keep `ModelConfig(block_size=128, vocab_size=96, ...)` and `Model(config)` whose "
                "`forward(idx, targets=None)` returns `(logits, loss)` with `logits.shape == (B, T, vocab_size)`.\n"
                "- Strict causality is verified mechanically: token `t` must NEVER influence logits at `< t`.\n"
                "- Keep total trainable parameters within ~0.5M–3.5M for fast CPU training."
            ),
            "default_categories": ["cs.LG", "cs.CL"],
        }

    if tf == "tabular":
        return _TABULAR_HARNESS_TEMPLATE, {
            "data": "~/.ml_researcher/lab_data/tabular_dataset.npz",
            "data_env": "",
            "data_mount_name": "tabular_dataset.npz",
            "data_sha256": "0" * 64,
            "metric": "val_acc",
            "metric_key": "final_val_acc",
            "metric_label": "Val Acc (%)",
            "throughput_key": "samples_per_sec",
            "throughput_label": "rows/s",
            "direction": "higher",
            "win_threshold": 1.5,
            "min_t_stat": 2.5,
            "seeds": 3,
            "default_steps": 200,
            "default_eval_interval": 40,
            "default_batch_size": 64,
            "smoke_checks": ["output_shape", "grad_flows", "param_range"],
            "required_classes": ["ModelConfig", "Model"],
            "param_range": [10000, 10000000],
            "allowed_metric_keys": [
                "final_val_acc", "best_val_acc", "final_val_loss", "samples_per_sec", "num_classes"
            ],
            "harness_args": {"in_features": 32, "num_classes": 10},
            "contract": (
                "- Keep `ModelConfig(in_features=32, num_classes=10, ...)` and `Model(config)` whose "
                "`forward(x, targets=None)` takes `(B, in_features)` and returns `(logits, loss)` with "
                "`logits.shape == (B, num_classes)`.\n"
                "- Pure PyTorch only; keep parameters compact (~50k–2M) for fast 3-seed CPU training."
            ),
            "default_categories": ["cs.LG", "stat.ML"],
        }

    # Default: image_classification (CIFAR-10 32x32)
    vit = lab_targets.load_target("tiny_vit_cifar")
    src = vit.harness_path.read_text(encoding="utf-8").replace(
        "from model import TinyViT, ViTConfig",
        "from model import Model as TinyViT, ModelConfig as ViTConfig",
    )
    return src, {
        "data": vit.data,
        "data_env": "",
        "data_mount_name": vit.data_mount_name,
        "data_sha256": vit.data_sha256,
        "metric": "val_acc",
        "metric_key": "final_val_acc",
        "metric_label": "Val Acc (%)",
        "throughput_key": "samples_per_sec",
        "throughput_label": "img/s",
        "direction": "higher",
        "win_threshold": 1.5,
        "min_t_stat": 2.5,
        "seeds": 3,
        "default_steps": 200,
        "default_eval_interval": 40,
        "default_batch_size": 64,
        "smoke_checks": ["output_shape", "grad_flows", "param_range"],
        "required_classes": ["ModelConfig", "Model"],
        "param_range": [50000, 15000000],
        "allowed_metric_keys": [
            "final_val_acc", "best_val_acc", "final_val_loss", "best_val_loss", "samples_per_sec", "num_classes"
        ],
        "harness_args": {"image_size": 32, "num_classes": 10, "train_samples": 4000, "val_samples": 5000},
        "contract": (
            "- Keep `ModelConfig(image_size=32, num_classes=10, ...)` and `Model(config)` whose "
            "`forward(x, targets=None)` takes `(B, 3, image_size, image_size)` and returns `(logits, loss)` with "
            "`logits.shape == (B, num_classes)`.\n"
            "- Pure PyTorch only (no torchvision/timm/einops); keep trainable parameters within ~0.5M–3.5M."
        ),
        "default_categories": ["cs.CV", "cs.LG"],
    }


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _render_manifest_toml(cfg: dict) -> str:
    lines = [
        f"id = {_toml_str(cfg['id'])}",
        f"name = {_toml_str(cfg['name'])}",
        f"description = {_toml_str(cfg['description'])}",
        "",
        f"editable_files = {json.dumps(cfg['editable_files'])}",
        f"harness = {_toml_str(cfg['harness'])}",
        f"harness_sha256 = {_toml_str(cfg['harness_sha256'])}",
        "",
        f"data = {_toml_str(cfg['data'])}",
        f"data_env = {_toml_str(cfg.get('data_env', ''))}",
        f"data_mount_name = {_toml_str(cfg['data_mount_name'])}",
        f"data_sha256 = {_toml_str(cfg['data_sha256'])}",
        "",
        f"metric = {_toml_str(cfg['metric'])}",
        f"metric_key = {_toml_str(cfg['metric_key'])}",
        f"metric_label = {_toml_str(cfg['metric_label'])}",
        f"throughput_key = {_toml_str(cfg['throughput_key'])}",
        f"throughput_label = {_toml_str(cfg['throughput_label'])}",
        f"direction = {_toml_str(cfg['direction'])}",
        f"win_threshold = {cfg['win_threshold']}",
        f"min_t_stat = {cfg.get('min_t_stat', 2.5)}",
        f"seeds = {cfg['seeds']}",
        "",
        f"default_steps = {cfg['default_steps']}",
        f"default_eval_interval = {cfg['default_eval_interval']}",
        f"default_batch_size = {cfg['default_batch_size']}",
        f"smoke_checks = {json.dumps(cfg['smoke_checks'])}",
        f"required_classes = {json.dumps(cfg['required_classes'])}",
        f"param_range = {json.dumps(cfg['param_range'])}",
        f"allowed_metric_keys = {json.dumps(cfg['allowed_metric_keys'])}",
        f"venv = {_toml_str(cfg.get('venv', ''))}",
        "",
        f"scout_queries = {json.dumps(cfg['scout_queries'])}",
        f"scout_categories = {json.dumps(cfg['scout_categories'])}",
        f"title_reject_terms = {json.dumps(cfg['title_reject_terms'])}",
        f"shortlist_rules = {_toml_str(cfg['shortlist_rules'])}",
        f"contract = {_toml_str(cfg['contract'])}",
        "",
        "[harness_args]",
    ]
    for k, v in (cfg.get("harness_args") or {}).items():
        lines.append(f"{k} = {_toml_str(v) if isinstance(v, str) else v}")
    return "\n".join(lines) + "\n"


def stage_new_target_from_repo(
    inspected: dict,
    fp: RepoFingerprint,
    limit: int = 8,
    staged_root: Path | None = None,
) -> dict:
    """Draft an unapproved custom target under `STAGED_TARGETS_DIR/<id>/` for human review,
    `bwrap` smoke-testing, and explicit hash-pinned approval."""
    tf = (fp.task_family or "image_classification").strip().lower()
    if tf not in ("image_classification", "causal_lm", "tabular"):
        tf = "image_classification"
    harness_src, preset = _harness_for_task_family(tf)

    root = (staged_root or lab_targets.STAGED_TARGETS_DIR).resolve()
    private_dir(root)
    raw_id = fp.suggested_target_id or (inspected.get("repo_slug") or "custom").split("/")[-1]
    tid = _unique_staged_id(_safe_target_id(raw_id), root)
    tname = (fp.suggested_target_name or f"{fp.model_family} ({tid})").strip()[:80]
    tdesc = (
        f"a compact CPU-trained pure-PyTorch {fp.model_family} baseline adapted from "
        f"{inspected['source_label']}"
    )

    # Draft clean single-file model.py via streaming 240s coder model
    raw_model_reply = g._busy_retry(
        "lab_draft_model",
        lambda: "".join(
            lab._chunk_text(ch)
            for ch in lab.LAB_CODER_LLM.stream([
                SystemMessage(prompt("LAB_DRAFT_MODEL", contract=preset["contract"])),
                HumanMessage(
                    f"REPO: {inspected['source_label']}\n"
                    f"MODEL FAMILY: {fp.model_family}\n"
                    f"TASK FAMILY: {tf}\n\n"
                    f"<repo_code>\n{inspected['context_text'][:14000]}\n</repo_code>"
                ),
            ])
        ),
    )
    _summary, model_src = lab._parse_model_response(raw_model_reply)
    ast_errors = lab_sandbox.validate_model_code(model_src, required_classes=tuple(preset["required_classes"]))

    cats = _sanitize_scout_categories(fp.scout_categories, preset["default_categories"])
    cat_clause = " OR ".join(f"cat:{c}" for c in cats[:2])
    fam_term = re.sub(r'["\\]+', "", fp.model_family).strip()[:40] or tid
    scout_queries = [
        f'({cat_clause}) AND (ti:"{fam_term}" OR abs:"{fam_term}")',
        f'({cat_clause}) AND (abs:"architecture" AND (abs:"residual" OR abs:"block" OR abs:"normalization"))',
    ]
    reject_terms = sorted({
        *(t.lower().strip() for t in (fp.title_reject_terms or []) if t.strip()),
        "jepa", "self-supervised", "contrastive", "diffusion", "survey", "benchmark", "rlhf", "grpo",
    })
    shortlist_rules = (
        f"ACCEPT papers that propose a concrete, self-contained, pure-PyTorch architectural change to a "
        f"{fp.model_family} ({tf.replace('_', ' ')}).\n"
        f"REJECT papers that require custom CUDA/Triton kernels, external libraries beyond PyTorch, "
        f"self-supervised/contrastive/JEPA/diffusion objectives, surveys, benchmarks, or cannot be implemented "
        f"inside a single `model.py`."
    )

    harness_sha = lab_sandbox.sha256_bytes(harness_src.encode("utf-8"))
    manifest_cfg = {
        "id": tid,
        "name": tname,
        "description": tdesc,
        "editable_files": ["model.py"],
        "harness": "train.py",
        "harness_sha256": harness_sha,
        **preset,
        "venv": "",
        "scout_queries": scout_queries,
        "scout_categories": cats,
        "title_reject_terms": reject_terms,
        "shortlist_rules": shortlist_rules,
    }

    stage_dir = root / tid
    # Stage inside a hidden temp parent so partial failures never leak broken drafts into Pending Staged Targets,
    # while keeping inner directory name == tid for load_target_from_dir() validation.
    tmp_parent = Path(tempfile.mkdtemp(prefix=f".staging_{tid}_", dir=str(root)))
    tmp_dir = tmp_parent / tid
    try:
        tmp_dir.mkdir()
        (tmp_dir / "model.py").write_text(model_src, encoding="utf-8")
        (tmp_dir / "train.py").write_text(harness_src, encoding="utf-8")
        (tmp_dir / "lab_target.toml").write_text(_render_manifest_toml(manifest_cfg), encoding="utf-8")

        meta = {
            "target_id": tid,
            "target_name": tname,
            "source_label": inspected["source_label"],
            "files_read": inspected["files_read"],
            "model_family": fp.model_family,
            "task_family": tf,
            "match_reason": fp.match_reason,
            "existing_components": fp.existing_components,
            "ast_errors": ast_errors,
            "suggestions_count": 0,
        }
        (tmp_dir / "draft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Discover verified past papers for this new target's backlog (best-effort: don't fail staging on S2/LLM 429)
        draft_target = lab_targets.load_target_from_dir(tmp_dir)
        curation_warning = ""
        try:
            suggestions = _curate_papers_for_spec(
                queries=fp.search_queries,
                existing_components=fp.existing_components,
                target_description=tdesc,
                shortlist_rules=shortlist_rules,
                filter_target=draft_target,
                excluded_ids=set(),
                limit=limit,
            )
        except Exception as e:
            log.warning("Backlog curation failed for staged target '%s'; continuing with empty backlog: %s", tid, e)
            suggestions = []
            curation_warning = str(e)[:200]

        backlog_lines = [f"# Past architecture papers discovered from {inspected['source_label']}\n"]
        for s in suggestions:
            backlog_lines.append(f"{s['arxiv_id']}  # {s['short_name']}\n")
        (tmp_dir / "backlog.txt").write_text("".join(backlog_lines), encoding="utf-8")

        meta["suggestions_count"] = len(suggestions)
        if curation_warning:
            meta["curation_warning"] = curation_warning
        (tmp_dir / "draft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if stage_dir.exists():
            # Race guard if another request created stage_dir concurrently while staging
            tid = _unique_staged_id(tid, root)
            manifest_cfg["id"] = tid
            meta["target_id"] = tid
            (tmp_dir / "lab_target.toml").write_text(_render_manifest_toml(manifest_cfg), encoding="utf-8")
            (tmp_dir / "draft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            stage_dir = root / tid
        os.replace(str(tmp_dir), str(stage_dir))
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)

    return {
        **inspected,
        "mode": "staged_new_target",
        "matched_target_id": "",
        "match_reason": fp.match_reason,
        "model_family": fp.model_family,
        "task_family": tf,
        "existing_components": fp.existing_components,
        "queries": [q.strip() for q in (fp.search_queries or []) if q.strip()][:5],
        "suggestions": suggestions,
        "staged_target_id": tid,
        "staged_dir": str(stage_dir),
        "ast_errors": ast_errors,
    }


def analyze_repo_or_stage_target(
    conn: sqlite3.Connection,
    repo: str,
    active_target: lab_targets.LabTarget,
    limit: int = 8,
    staged_root: Path | None = None,
) -> dict:
    """Unified entry point:
      - If `repo` is empty -> discovers past papers for `active_target`.
      - If `repo` matches an existing target (built-in or user-approved) -> discovers past papers for that target.
      - If `repo` does NOT match any existing target -> stages a new reviewable target under `STAGED_TARGETS_DIR`.
    """
    if not (repo or "").strip():
        return discover_past_papers(active_target, conn, repo="", limit=limit)

    all_targets = lab_targets.list_targets()
    by_id = {t.id: t for t in all_targets}
    inspected = inspect_repo_architecture(repo=repo, target=active_target)
    fp = _fingerprint_repo(inspected, all_targets)

    matched_id = (fp.matched_target_id or "").strip()
    if matched_id and matched_id in by_id:
        tgt = by_id[matched_id]
        excluded = set(lab_targets.load_backlog(tgt)) | lab.seen_arxiv_ids(conn, tgt.id)
        suggestions = _curate_papers_for_spec(
            queries=fp.search_queries,
            existing_components=fp.existing_components,
            target_description=tgt.description,
            shortlist_rules=tgt.shortlist_rules,
            filter_target=tgt,
            excluded_ids=excluded,
            limit=limit,
        )
        return {
            **inspected,
            "mode": "matched",
            "matched_target_id": tgt.id,
            "match_reason": fp.match_reason,
            "model_family": fp.model_family,
            "existing_components": fp.existing_components,
            "queries": [q.strip() for q in (fp.search_queries or []) if q.strip()][:5],
            "suggestions": suggestions,
        }

    return stage_new_target_from_repo(inspected, fp, limit=limit, staged_root=staged_root)


_SUPPORTED_TASK_FAMILIES = ("image_classification", "causal_lm", "tabular")


def _read_draft_meta(stage_dir: Path) -> dict:
    meta_file = stage_dir / "draft_meta.json"
    if not meta_file.is_file():
        return {}
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def staged_smoke_is_valid(stage_dir: Path) -> bool:
    """True only when a passing bwrap smoke test has been recorded for the exact current `model.py` and `train.py`."""
    stage_dir = stage_dir.resolve()
    meta = _read_draft_meta(stage_dir)
    if meta.get("smoke_passed") is not True:
        return False
    model_file = stage_dir / "model.py"
    harness_file = stage_dir / "train.py"
    if not (model_file.is_file() and harness_file.is_file()):
        return False
    cur_model_sha = lab_sandbox.sha256_bytes(model_file.read_bytes())
    cur_harness_sha = lab_sandbox.sha256_bytes(harness_file.read_bytes())
    return (
        meta.get("smoke_model_sha256") == cur_model_sha
        and meta.get("smoke_harness_sha256") == cur_harness_sha
    )


def smoke_test_staged_target(stage_dir: Path, venv: str = "") -> lab_sandbox.SandboxResult:
    """Run the staged target's `model.py` + `train.py` smoke test inside the zero-network `bwrap` sandbox
    and persist the hash-bound pass/fail result in `draft_meta.json`."""
    stage_dir = stage_dir.resolve()
    tgt = lab_targets.load_target_from_dir(stage_dir)
    venv_dir: Path | None = lab_sandbox.validate_venv_path(venv) if (venv or "").strip() else None
    model_bytes = tgt.model_path.read_bytes()
    harness_bytes = tgt.harness_path.read_bytes()
    res = lab_sandbox.run_in_sandbox(
        model_bytes.decode("utf-8"),
        None,
        mode="smoke",
        timeout_s=lab.SMOKE_TIMEOUT_S,
        venv_dir=venv_dir,
        target=tgt,
        verify_data_hash=False,
    )
    meta = _read_draft_meta(stage_dir)
    meta["smoke_passed"] = bool(res.ok)
    meta["smoke_model_sha256"] = lab_sandbox.sha256_bytes(model_bytes)
    meta["smoke_harness_sha256"] = lab_sandbox.sha256_bytes(harness_bytes)
    if res.ok:
        meta["smoke_n_params"] = res.metrics.get("n_params")
        meta["smoke_grads_checked"] = res.metrics.get("grads_checked")
    (stage_dir / "draft_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return res


def _safe_mount_name(filename: str) -> str:
    """Return a clean sandbox mount filename matching `lab_targets._VALID_FILENAME` (handles spaces, parens, etc.)."""
    name = (filename or "").strip()
    if lab_targets._VALID_FILENAME.match(name):
        return name
    p = Path(name)
    # Preserve compound suffixes like .tar.gz while sanitizing stem
    suffixes = [s for s in p.suffixes[-2:] if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", s)]
    ext = "".join(suffixes)
    stem = name[: -len(ext)] if ext and name.endswith(ext) else p.stem
    clean_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._-")
    if not clean_stem or not clean_stem[0].isalnum():
        clean_stem = "dataset"
    max_stem = max(1, 64 - len(ext))
    candidate = f"{clean_stem[:max_stem]}{ext}"
    if lab_targets._VALID_FILENAME.match(candidate):
        return candidate
    return "dataset.bin"


def approve_staged_target(
    stage_dir: Path,
    data_path: str,
    venv: str = "",
    user_targets_root: Path | None = None,
    require_smoke: bool = True,
    allow_overwrite: bool = False,
    conn: sqlite3.Connection | None = None,
    repo_dir: Path | None = None,
) -> lab_targets.LabTarget:
    """Verify audited harness template integrity, mandatory passing bwrap smoke test, AST, allowed dataset path,
    safe venv path, and overwrite guard; validate the updated manifest without corrupting `stage_dir`, then
    pin `data_sha256` + `harness_sha256` and promote into `USER_TARGETS_DIR/<id>/`."""
    stage_dir = stage_dir.resolve()
    manifest_file = stage_dir / "lab_target.toml"
    raw = tomllib.loads(manifest_file.read_text(encoding="utf-8"))
    tid = str(raw.get("id") or "").strip()

    builtin_ids = {t.id for t in lab_targets.list_targets(include_user=False)}
    if tid in builtin_ids:
        raise ValueError(f"Target ID '{tid}' collides with a built-in target.")

    # Defence in depth: verify staged train.py still matches our audited built-in template byte-for-byte
    meta = _read_draft_meta(stage_dir)
    task_family = str(meta.get("task_family") or "").strip().lower()
    if task_family not in _SUPPORTED_TASK_FAMILIES:
        raise ValueError(
            f"Cannot approve target '{tid}': unknown or missing task_family '{task_family}' in draft_meta.json."
        )
    expected_harness_bytes = _harness_for_task_family(task_family)[0].encode("utf-8")
    harness_path = stage_dir / str(raw["harness"])
    if not harness_path.is_file():
        raise ValueError(f"Cannot approve target '{tid}': missing harness file '{raw['harness']}'.")
    actual_harness_bytes = harness_path.read_bytes()
    if actual_harness_bytes != expected_harness_bytes:
        raise ValueError(
            f"Cannot approve target '{tid}': '{raw['harness']}' does not match the audited "
            f"'{task_family}' harness template."
        )

    # Require a passing bwrap smoke test bound to the exact current model.py + train.py hashes
    if require_smoke and not staged_smoke_is_valid(stage_dir):
        raise ValueError(
            "Run a passing bwrap smoke test on the current model.py before approving this target."
        )

    model_src = (stage_dir / "model.py").read_text(encoding="utf-8")
    req_classes = tuple(raw.get("required_classes") or ("ModelConfig", "Model"))
    ast_errs = lab_sandbox.validate_model_code(model_src, required_classes=req_classes)
    if ast_errs:
        raise ValueError("Cannot approve target; model.py failed static check: " + "; ".join(ast_errs[:4]))

    # Harden dataset & venv paths (blocks credentials, hidden files/folders, /, $HOME, /usr, non-venvs)
    resolved_data = lab_sandbox.validate_dataset_path(data_path)
    resolved_venv_str = ""
    if (venv or "").strip():
        resolved_venv_str = str(lab_sandbox.validate_venv_path(venv))

    # Refuse silent overwrite of an existing custom target unless explicitly confirmed
    dest_root = (user_targets_root or lab_targets.USER_TARGETS_DIR).resolve()
    dest_dir = dest_root / tid
    existed = dest_dir.exists()
    if existed and not allow_overwrite:
        raise FileExistsError(
            f"Custom target '{tid}' already exists; confirm overwrite explicitly before replacing it."
        )

    data_sha = lab_sandbox.sha256_file(resolved_data)
    harness_sha = lab_sandbox.sha256_bytes(actual_harness_bytes)

    updated = dict(raw)
    updated["data"] = str(resolved_data)
    updated["data_env"] = ""
    updated["data_mount_name"] = _safe_mount_name(resolved_data.name)
    updated["data_sha256"] = data_sha
    updated["harness_sha256"] = harness_sha
    updated["venv"] = resolved_venv_str
    if "scout_categories" in updated:
        updated["scout_categories"] = _sanitize_scout_categories(
            updated.get("scout_categories"), _harness_for_task_family(task_family)[1]["default_categories"]
        )
    rendered_toml = _render_manifest_toml(updated)

    # Validate rendered manifest in a temp directory BEFORE mutating stage_dir/lab_target.toml
    with tempfile.TemporaryDirectory(prefix="mlr-manifest-check-") as check_tmp:
        chk = Path(check_tmp) / tid
        chk.mkdir()
        (chk / "lab_target.toml").write_text(rendered_toml, encoding="utf-8")
        (chk / str(updated["harness"])).write_bytes(actual_harness_bytes)
        for ef in updated.get("editable_files") or ["model.py"]:
            src_ef = stage_dir / str(ef)
            if src_ef.is_file():
                (chk / str(ef)).write_bytes(src_ef.read_bytes())
        lab_targets.load_target_from_dir(chk)

    # Atomically replace staged lab_target.toml only after full validation passes
    fd, tmp_toml = tempfile.mkstemp(prefix=".manifest.", dir=str(stage_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(rendered_toml)
        os.replace(tmp_toml, manifest_file)
    except Exception:
        if os.path.exists(tmp_toml):
            os.unlink(tmp_toml)
        raise

    private_dir(dest_root)
    if existed:
        shutil.rmtree(dest_dir)
    shutil.move(str(stage_dir), str(dest_dir))
    approved = lab_targets.load_target_from_dir(dest_dir)

    # When overwriting an existing custom target, reset its cached baseline/seen state and stale git repo
    if existed:
        if conn is not None:
            lab.clear_target_state(conn, tid)
        reset_repo = (
            repo_dir
            if repo_dir is not None
            else (approved.default_repo_dir if user_targets_root is None else None)
        )
        if reset_repo is not None and reset_repo.exists():
            shutil.rmtree(reset_repo)
    return approved


def discard_staged_target(stage_id: str, staged_root: Path | None = None) -> bool:
    root = (staged_root or lab_targets.STAGED_TARGETS_DIR).resolve()
    if not lab_targets._VALID_ID.match(stage_id):
        return False
    target_dir = root / stage_id
    if target_dir.is_dir():
        shutil.rmtree(target_dir)
        return True
    return False


def append_to_backlog(target: lab_targets.LabTarget, entries: list[tuple[str, str]]) -> list[str]:
    """Validate, deduplicate, and atomically append `(arxiv_id, comment)` lines to `target.backlog_path`.
    Returns the list of newly added arXiv IDs."""
    existing = set(lab_targets.load_backlog(target))
    to_add: list[tuple[str, str]] = []
    seen_new: set[str] = set()
    for raw_aid, raw_comment in entries:
        parsed = tools._parse_arxiv_id(str(raw_aid).strip())
        if not parsed:
            raise ValueError(f"Invalid arXiv ID: '{raw_aid}'")
        aid = parsed[1]
        if aid in existing or aid in seen_new:
            continue
        seen_new.add(aid)
        clean_comment = re.sub(r"[\r\n\t]+", " ", str(raw_comment or "")).strip()[:100]
        to_add.append((aid, clean_comment))

    if not to_add:
        return []

    path = target.backlog_path
    prev = path.read_text(encoding="utf-8") if path.is_file() else ""
    if prev and not prev.endswith("\n"):
        prev += "\n"
    new_lines = "".join(f"{aid}  # {comment}\n" if comment else f"{aid}\n" for aid, comment in to_add)
    updated = prev + new_lines

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".backlog.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(updated)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return [aid for aid, _ in to_add]
