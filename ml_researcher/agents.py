"""Launchable Tier-1 research agents (Paper-to-Code Deep Dive, Code vs. Paper Auditor, Flashcard Maker).

Every agent runs inside a background job (jobs.py) under strict security and budget invariants:
  - Zero arbitrary URL fetching: only validated arXiv IDs, search-discovered GitHub repos, local indexes,
    attached files (through attachments.py), and the provider's hosted sandbox (sandbox.py).
  - Unconditional output URL scrubbing via guards.filter_urls() on every report and every flashcard.
  - Automatic secret redaction via codeindex.redact() on GitHub file reads and attached code/notebooks.
  - Cooperative cancellation (ctx.check_cancel()) and hard LLM call / wall-clock budgets.
"""
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from . import attachments, guards, pdfworker, study, tools, urlreader, websearch
from . import graph as g
from .budget import fit_sections as _fit_sections
from .llm import MAIN_LLM, structured, text_of
from .prompts import prompt

log = logging.getLogger("ml_researcher.agents")


@dataclass(frozen=True)
class AgentSpec:
    id: str
    name: str
    icon: str
    description: str
    runner: Callable[[dict, object], dict]
    max_llm_calls: int = 6
    max_wall_secs: float = 600.0


class FlashcardItem(BaseModel):
    question: str = Field(description="Self-contained, unambiguous flashcard question with LaTeX $...$ where needed")
    answer: str = Field(description="Concise 2-5 sentence answer with exact formulas, intuition, or code details")
    category: Literal["concept", "derivation", "implementation", "comparison"] = "concept"
    source_ref: str = Field(default="", description="Exact file/page/section, conversation, or arXiv ID")


class FlashcardDeck(BaseModel):
    deck_title: str = Field(description="Short descriptive title for this flashcard deck")
    cards: list[FlashcardItem] = Field(default_factory=list)


class ClaimToVerify(BaseModel):
    claim: str = Field(description="One atomic factual or mathematical claim to verify")
    search_query: str = Field(description="Short keyword query to look up evidence in notes or arXiv")


class ClaimList(BaseModel):
    claims: list[ClaimToVerify] = Field(default_factory=list)


def _invoke(ctx, runnable, messages: list):
    """A background agent's model call with the chat's back-off on provider 429s (graph._busy_retry: wait 10 s,
    then 30 s, retrying the same model), checking for Cancel before every attempt, so one transient "busy"
    doesn't fail a multi-minute job."""
    def call():
        ctx.check_cancel()
        return runnable.invoke(messages)
    return g._busy_retry("agent", call)


def _generate_flashcards(
    material: str,
    label: str,
    count: int,
    style: str,
    allowed_urls: list[str],
    ctx,
) -> tuple[str, list[dict]]:
    """Shared URL-scrubbed, deduplicated FlashcardDeck generator for Flashcard Maker, Weak-Spot & Lecture agents."""
    ctx.consume_llm_budget()
    deck = _invoke(ctx, structured(MAIN_LLM, FlashcardDeck), [
        SystemMessage(prompt("AGENT_FLASHCARD_MAKER", count=count, style=style)),
        HumanMessage(f"Topic / Deck focus: {label}\n\n<source_material>\n{material[:40000]}\n</source_material>"),
    ])
    clean_cards: list[dict] = []
    seen_q: set[str] = set()
    for card in (deck.cards or [])[:count]:
        q = _scrub(card.question.strip(), allowed_urls)
        a = _scrub(card.answer.strip(), allowed_urls)
        ref = _scrub(card.source_ref.strip(), allowed_urls)
        key = q.lower()
        if len(q) > 5 and a and key not in seen_q:
            seen_q.add(key)
            clean_cards.append({
                "question": q,
                "answer": a,
                "category": card.category,
                "source_ref": ref,
            })
    deck_title = _scrub((deck.deck_title or label).strip(), allowed_urls)
    return deck_title, clean_cards


def _scrub(text: str, allowed_urls: list[str]) -> str:
    cleaned, removed = guards.filter_urls(text or "", allowed_urls)
    if removed:
        log.warning("agent scrubbed %d unverified link(s)", len(removed), extra={"json_fields": {
            "event": "url_removed", "node": "agent", "count": len(removed), "urls": removed[:5]}})
    return cleaned


_KW_STOP = frozenset((  # noqa: SIM905 - a word list reads better
    "a an the of for with via and on in to from towards toward using is are by at as its we our into through "
    "beyond what how why do does can be language python survey review overview tutorial novel improved approach"
).split())
_SURVEY_WORDS = frozenset({"survey", "review", "overview", "tutorial"})
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-]*|\d+")


def _keywords(text: str, n: int = 4) -> str:
    """A short search query from a long title ('Flow Matching for Generative Modeling' -> 'Flow Matching
    Generative Modeling'): GitHub repo search needs every word to match, so full titles usually find nothing."""
    out: list[str] = []
    for w in _WORD.findall(text or ""):
        if w.lower() in _KW_STOP or (len(w) < 3 and not w.isdigit()):
            continue
        if w.lower() not in (o.lower() for o in out):
            out.append(w)
        if len(out) >= n:
            break
    return " ".join(out) or (text or "").strip()[:60]


def _pick_paper(papers: list[dict], topic: str) -> int:
    """Index of the search hit to read: one whose title contains (nearly) all of the topic's words, else the
    top-ranked hit."""
    want = {w.lower() for w in _WORD.findall(topic or "") if w.lower() not in _KW_STOP}
    if want:
        for i, p in enumerate(papers):
            have = {w.lower() for w in _WORD.findall(str(p.get("title") or ""))}
            if len(want & have) >= 0.8 * len(want):
                return i
    return 0


def _paper_missing(ctx, problem: str, enough: bool, error: Exception | None = None) -> None:
    """A paper could not be read. With enough others the job goes on, and its steps and report name the missing one.
    Otherwise it fails now, with the reason for every paper that is missing."""
    if enough:
        ctx.leave_out(problem)
    elif error and not ctx.left_out:
        raise error
    else:
        raise RuntimeError(f"Too few papers could be read: {'; '.join([*ctx.left_out, problem])}") from error


def _require_uploaded_file(file_meta: dict) -> dict:
    """Verify an agent job's file parameter points to a regular file inside `attachments.DOC_DIR`."""
    if not isinstance(file_meta, dict) or not file_meta.get("path"):
        raise ValueError("Missing uploaded document path.")
    valid = attachments._in_doc_dir(file_meta["path"])
    if valid is None:
        raise ValueError("Uploaded document must reside inside the uploads folder and cannot be a symlink.")
    return {**file_meta, "path": str(valid), "ext": valid.suffix.lower().lstrip(".")}


def _read_attached(ctx, file_meta: dict, idx: int, query: str, optional: bool) -> tuple[str, dict] | None:
    """An uploaded paper as (text block, metadata). None if it has no text or the PDF reader had to be stopped on it,
    and the agent can do without it (see _paper_missing)."""
    safe_meta = _require_uploaded_file(file_meta)
    try:
        block, meta = attachments.prepare_document_block(safe_meta, idx, query=query)
    except pdfworker.HelperDied as e:
        _paper_missing(ctx, str(e), optional, e)
        return None
    if not meta["chars"]:
        _paper_missing(ctx, f"'{meta['name']}': no text could be read from this file", optional)
        return None
    return block, meta


def _arxiv_problem(arxiv_id: str, res: dict) -> str:
    """Why arxiv_read_paper failed, with the paper's ID."""
    why = " ".join(str(res.get("message") or "unknown error").split())[:200]
    return why if arxiv_id in why else f"arXiv:{arxiv_id}: {why}"


def _try_budget(ctx, reserve: int = 0) -> bool:
    """Count one optional model call (sandbox run, grounded web search) against the agent's budget, or return
    False when it would leave fewer than `reserve` calls, so optional steps are skipped instead of failing."""
    has = getattr(ctx, "has_llm_budget", None)
    if has is not None and not has(reserve):
        return False
    ctx.consume_llm_budget()
    return True


def _collect_urls(allowed: list[str], res: dict) -> list[str]:
    for u in guards.source_urls(res):
        if u not in allowed:
            allowed.append(u)
    return allowed


def _collect_hits(hits: list[dict], res: dict) -> list[dict]:
    hits.extend(g._source_hits(res))
    return hits


def _flag_untrusted(where: str, text: str) -> None:
    if matches := guards.suspicious(text):
        log.warning("suspicious text in agent %s: %s", where, matches[:5], extra={"json_fields": {
            "event": "injection_suspect", "where": f"agent:{where}", "phrases": matches[:5]}})


def _format_notes_hits(res: dict) -> str:
    if res.get("status") != "ok" or not res.get("hits"):
        return "(no matching notes found)"
    parts = []
    for h in res["hits"][:8]:
        sec = f" [{h['section']}]" if h.get("section") else ""
        parts.append(f"--- {h.get('name', 'note')}{sec} ---\n{str(h.get('text', ''))[:2200]}")
    return "\n\n".join(parts)


def _format_code_hits(res: dict) -> str:
    if res.get("status") != "ok" or not res.get("hits"):
        return "(no matching local code found)"
    parts = []
    for h in res["hits"][:8]:
        loc = f"{h.get('rel_path') or h.get('name')} :: {h.get('symbol', '?')} (line {h.get('line', '?')})"
        parts.append(f"--- {loc} ---\n{str(h.get('text', ''))[:2400]}")
    return "\n\n".join(parts)


def _format_arxiv_sections(res: dict) -> str:
    if res.get("status") != "ok":
        return f"(could not read paper: {res.get('message', 'unknown error')})"
    secs = "\n\n".join(f"[Paper section {s['index']}]\n{s['text']}" for s in res.get("sections") or [])
    return f"Title: {res.get('title', '')}\nURL: {res.get('url', '')}\n\n{secs}"


def _format_citations(res: dict) -> str:
    if res.get("status") != "ok":
        return "(citation graph unavailable)"
    lines = [f"Paper: {res.get('title', '')} (citations: {res.get('citation_count', 0)})"]
    if refs := res.get("references"):
        lines.append("Key references (prerequisites):")
        for r in refs[:5]:
            url_part = f" — {r['url']}" if r.get("url") else ""
            lines.append(f"- {r['title']} ({r.get('year') or '?'}, {r.get('citations', 0)} cites){url_part}")
    if cits := res.get("cited_by"):
        lines.append("Notable follow-ups (cited by):")
        for c in cits[:5]:
            url_part = f" — {c['url']}" if c.get("url") else ""
            lines.append(f"- {c['title']} ({c.get('year') or '?'}, {c.get('citations', 0)} cites){url_part}")
    return "\n".join(lines)


def _optional_math_check(report: str, request: str, allowed_urls: list[str], ctx, enabled: bool) -> str:
    if not enabled or g.SANDBOX is None:
        return report
    if not g.wants_math_check(report, request):
        return report
    ctx.check_cancel()
    if not _try_budget(ctx):
        ctx.step("Math check skipped", status="error", detail="model-call budget used")
        return report
    ctx.step("Verifying key derivations with SymPy")
    try:
        run = g.SANDBOX.run(g.MATH_CHECK_PROMPT, f"<text>\n{report[:g.MAX_MATH_TEXT]}\n</text>")
        checks = g.parse_checks(f"{run.output}\n{run.prose}")
        if checks and run.code:
            sec = _scrub(g.math_section(checks), allowed_urls)
            return f"{report.rstrip()}\n\n{sec}"
    except Exception as e:
        ctx.step("Math check skipped", status="error", detail=f"{type(e).__name__}: {str(e)[:160]}")
    return report


_NON_CORE_DIRS = ("test", "tests", "example", "examples", "docs", "doc", "scripts", "benchmarks", "notebooks")
_METHOD_NAMES = (
    "loss", "path", "sampler", "solver", "trainer", "schedule", "objective",
    "diffusion", "flow", "ode", "rope", "rotary", "embedding", "attention",
)
_CORE_NAMES = ("model", "models", "module", "layer", "network", "net", "arch", "transformer")
_BACKBONE_NAMES = ("unet", "resnet", "convnext", "vgg", "backbone")
_UTILITY_PREFIXES = (
    "nvtx", "profil", "log", "util", "helper", "visual", "plot", "config", "const", "setup", "conftest",
)


def _pick_code_file(repo: str, label: str, allowed_urls: list[str], focus: str = "") -> dict | None:
    """The repo's most likely method/core implementation file: merges topic-targeted, PyTorch `nn.Module`, and general
    `def` code searches (falling back to `class`, then top-level repo contents for repos not in GitHub's code index).
    Judges primarily by filename stem (focus words first), boosting method/core files and penalising private/utility."""
    kws = {k.lower() for k in _keywords(f"{focus} {label}", 6).split()}
    by_path: dict[str, dict] = {}
    topic_kw = _keywords(focus or label, 2)
    queries = []
    if topic_kw:
        queries.append(f"{topic_kw} language:python")
    queries += ['"nn.Module" language:python', "def language:python"]
    for q in queries:
        res = tools.github_code_search(q, repo=repo, max_results=8)
        _collect_urls(allowed_urls, res)
        for f in res.get("files") or []:
            if str(f.get("repo", "")).lower() == repo.lower() and str(f.get("path", "")).endswith(".py"):
                by_path.setdefault(f["path"], f)
    if not by_path:
        res = tools.github_code_search("class language:python", repo=repo, max_results=8)
        _collect_urls(allowed_urls, res)
        for f in res.get("files") or []:
            if str(f.get("repo", "")).lower() == repo.lower() and str(f.get("path", "")).endswith(".py"):
                by_path.setdefault(f["path"], f)
    if not by_path:
        res = tools.github_list_files(repo)
        _collect_urls(allowed_urls, res)
        for f in res.get("files") or []:
            if str(f.get("path", "")).endswith(".py"):
                by_path.setdefault(f["path"], f)
    if not by_path:
        return None
    files = list(by_path.values())

    def score(f: dict) -> float:
        path = f["path"].lower()
        parts = path.split("/")
        stem = parts[-1]
        base = stem.removesuffix(".py")
        stem_toks = set(re.findall(r"[a-z0-9]+", base))
        dir_toks = set(re.findall(r"[a-z0-9]+", "/".join(parts[:-1])))
        s = 3.0 * len(stem_toks & kws) + 0.5 * len((dir_toks - stem_toks) & kws)
        s -= 0.3 * len(stem_toks - kws)          # tie-break: vision_transformer.py beats vision_transformer_hybrid.py
        s += 3.0 if (stem_toks & set(_METHOD_NAMES)) else 0.0
        s += 1.5 if (stem_toks & set(_CORE_NAMES)) else 0.0
        if (stem_toks & set(_BACKBONE_NAMES)) and not (kws & set(_BACKBONE_NAMES)):
            s -= 1.5
        if stem.startswith("_"):
            s -= 3.5
        if any(t.startswith(_UTILITY_PREFIXES) for t in stem_toks):
            s -= 3.0
        if any(p in _NON_CORE_DIRS or p.startswith("test_") for p in parts[:-1]) or stem.startswith("test_"):
            s -= 4.0
        return s - 0.1 * len(parts)

    return max(files, key=score)                  # max() keeps the search's order among equal scores


_LIST_REPO_WORDS = frozenset({
    "awesome", "papers", "daily", "arxiv", "list", "survey", "reading", "curated", "collection",
})


def _pick_repo(repos: list[dict], query: str, cites_arxiv: set[str] | None = None) -> dict:
    """Rank candidate GitHub repos by keyword overlap in repo name/description + log(stars) + a modest bonus for
    repos whose README cites the paper's arXiv ID. Citing repos still need >= 1 title keyword (filtering out daily
    arXiv listing repos like coronavirus_data_every_day), keyword-only repos need >= 2 when citing repos exist,
    and paper-listing/awesome repos are penalised."""
    kws = {k.lower() for k in _keywords(query, 8).split()}
    cited = {n.lower() for n in (cites_arxiv or ())}

    def toks(r: dict) -> tuple[str, set[str], set[str]]:
        name = str(r.get("name") or "").lower()
        return (
            name,
            set(re.findall(r"[a-z0-9]+", name)),
            set(re.findall(r"[a-z0-9]+", str(r.get("description") or "").lower())),
        )

    pool = repos
    if kws:
        # Citing repos still need >= 1 title keyword so daily arXiv listing repos don't qualify automatically.
        # When any qualifying citing repo exists, keyword-only repos must match >= 2 keywords (if query has >= 2).
        valid_cited = [r for r in repos if (t := toks(r))[0] in cited and len((t[1] | t[2]) & kws) >= 1]
        min_kw = 2 if (valid_cited and len(kws) >= 2) else 1
        qualified = [
            r for r in repos
            if ((t := toks(r))[0] in cited and len((t[1] | t[2]) & kws) >= 1)
            or (t[0] not in cited and len((t[1] | t[2]) & kws) >= min_kw)
        ]
        if qualified:
            pool = qualified

    def score(r: dict) -> float:
        name, name_toks, desc_toks = toks(r)
        stars = max(0, int(r.get("stars") or 0))
        list_penalty = -4.0 if (name_toks & _LIST_REPO_WORDS) else 0.0
        return (
            3.0 * len(name_toks & kws)
            + 1.0 * len(desc_toks & kws)
            + 0.6 * math.log1p(stars)
            + (1.0 if name in cited else 0.0)
            + list_penalty
        )

    return max(pool, key=score)


def _resolve_canonical_paper(topic: str, allowed_urls: list[str]) -> dict | None:
    """Resolve a topic (e.g. 'ViT', 'RoPE', 'Rotary Position Embedding', 'Flow Matching') to the most-cited matching
    arXiv paper via Semantic Scholar / OpenAlex. Matches against title OR abstract (so 'ViT' hits 'An Image is Worth
    16x16 Words' and 'RoPE' hits 'RoFormer') while ranking survey/review/overview/tutorial papers down."""
    want = {w.lower() for w in _WORD.findall(topic or "") if w.lower() not in _KW_STOP}
    if not want:
        return None
    res = tools.find_canonical_paper(topic, max_results=8)
    if res.get("status") != "ok" or not res.get("papers"):
        return None
    _collect_urls(allowed_urls, res)

    candidates: list[tuple[float, dict]] = []
    only_word = next(iter(want)) if len(want) == 1 else ""
    for p in res["papers"]:
        title = str(p.get("title") or "")
        abstract = str(p.get("abstract") or "")
        title_toks = {w.lower() for w in _WORD.findall(title)}
        abs_toks = {w.lower() for w in _WORD.findall(abstract)}
        all_toks = title_toks | abs_toks
        cites = int(p.get("citations") or 0)

        matched = False
        if len(want) >= 2:
            matched = (
                len(want & title_toks) >= 0.6 * len(want)
                or want <= all_toks
                or (not abstract.strip() and bool(p.get("matched_query")) and cites >= 1000)
            )
        else:
            in_title = only_word in title_toks or f"{only_word}s" in title_toks
            in_abs = only_word in abs_toks or f"{only_word}s" in abs_toks
            defines_acronym = bool(re.search(rf"\(\s*{re.escape(only_word)}s?\s*\)", abstract, re.I))
            if (
                (in_title and cites >= 100)
                or (in_abs and (cites >= 1000 or (defines_acronym and cites >= 100)))
                or (not abstract.strip() and bool(p.get("matched_query")) and cites >= 1000)
            ):
                matched = True
        if not matched:
            continue

        is_survey = bool(title_toks & _SURVEY_WORDS)
        eff_cites = cites * (0.05 if is_survey else 1.0)
        candidates.append((eff_cites, p))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _fetch_top_github_implementation(
    query: str, allowed_urls: list[str], ctx, arxiv_id: str = "", focus: str = ""
) -> tuple[str, list[str]]:
    """Find the paper's implementation on GitHub and safely read its README + the most likely method/core Python file.
    Merges repos whose README cites `arxiv_id` with a concise 2-word keyword search so canonical implementations that
    cite a follow-up paper (e.g. facebookresearch/flow_matching) are included alongside direct-citation repos."""
    ctx.check_cancel()
    by_name: dict[str, dict] = {}
    cites_arxiv: set[str] = set()
    how_parts: list[str] = []
    if arxiv_id:
        gh_arx = tools.github_search(f"{arxiv_id} in:readme language:python", max_results=6)
        _collect_urls(allowed_urls, gh_arx)
        if gh_arx.get("status") == "ok":
            for r in gh_arx.get("repos") or []:
                key = str(r.get("name") or "").lower()
                if key:
                    by_name.setdefault(key, r)
                    cites_arxiv.add(key)
            if cites_arxiv:
                how_parts.append(f"README cites arXiv:{arxiv_id}")
    kw = _keywords(query, 2)
    if kw:
        gh_kw = tools.github_search(f"{kw} language:python", max_results=6)
        _collect_urls(allowed_urls, gh_kw)
        if gh_kw.get("status") == "ok" and gh_kw.get("repos"):
            for r in gh_kw["repos"]:
                key = str(r.get("name") or "").lower()
                if key:
                    by_name.setdefault(key, r)
            how_parts.append(f"keyword search '{kw}'")
    if not by_name:
        ctx.step("No matching GitHub repository found", status="error", detail="; ".join(how_parts) or query[:60])
        return "(no matching GitHub repositories found)", []

    repos = list(by_name.values())
    gh_links = [r["url"] for r in repos if r.get("url")]
    lines = [
        f"- {r['name']} ({r.get('stars', 0)}★) {r['url']}: {r.get('description', '')}"
        for r in repos
    ]
    chosen = _pick_repo(repos, query, cites_arxiv=cites_arxiv)
    top_repo = chosen["name"]
    how = (f"README cites arXiv:{arxiv_id}" if top_repo.lower() in cites_arxiv
           else (f"keyword search '{kw}'" if kw else "; ".join(how_parts)))
    kept: list[str] = []
    for r in repos:
        if r["name"] == top_repo:
            continue
        if kept and len(", ".join([*kept, r["name"]])) > 180:
            break
        kept.append(r["name"])
    others = ", ".join(kept)
    ctx.step(f"Chose GitHub repo {top_repo} ({chosen.get('stars', 0)}★, {how})",
             detail=f"other candidates: {others}" if others else "")

    # Strict allow-list: only read from `top_repo`, which came directly from github_search above
    readme = tools.github_read_file(top_repo, "README.md")
    _collect_urls(allowed_urls, readme)
    if readme.get("status") == "ok" and readme.get("content"):
        _flag_untrusted("github_readme", readme["content"])
        lines.append(f"\n--- {top_repo}/README.md ({readme['url']}) ---\n{readme['content'][:3500]}")

    cf = _pick_code_file(top_repo, query, allowed_urls, focus=focus)
    if cf:
        ctx.step(f"Reading {top_repo}/{cf['path']}")
        fres = tools.github_read_file(top_repo, cf["path"])
        _collect_urls(allowed_urls, fres)
        if fres.get("status") == "ok" and fres.get("content"):
            _flag_untrusted("github_code", fres["content"])
            lines.append(f"\n--- {top_repo}/{fres['path']} ({fres['url']}) ---\n{fres['content'][:4500]}")
            if fres.get("url") and fres["url"] not in gh_links:
                gh_links.append(fres["url"])
    return "\n".join(lines), gh_links


# ------------------------------------------------------------------ Agent 1: Paper-to-Code Deep Dive

def run_paper_to_code(params: dict, ctx) -> dict:
    raw_aid = (params.get("arxiv_id") or "").strip()
    topic = (params.get("topic") or "").strip()
    focus = (params.get("focus") or "").strip()
    file_meta = params.get("file") if isinstance(params.get("file"), dict) else None
    verify_math = bool(params.get("verify_math", True))

    if not raw_aid and not topic and not file_meta:
        raise ValueError("Provide an arXiv ID, a paper topic, or an attached PDF.")

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    attached_files: list[dict] = []
    sections: list[str] = []

    paper_id = ""
    paper_title = topic
    if raw_aid:
        parsed = tools._parse_arxiv_id(raw_aid)
        if not parsed:
            raise ValueError(
                f"Invalid arXiv ID '{raw_aid}'. Pass an ID like '2210.02747' (arbitrary URLs are blocked)."
            )
        paper_id = parsed[1]

    if file_meta:
        ctx.check_cancel()
        ctx.step(f"Reading attached file {file_meta.get('name', 'document')}")
        if read := _read_attached(ctx, file_meta, 1, focus or topic, optional=bool(paper_id or topic)):
            block, meta = read
            attached_files.append(meta)
            sections.append(f"ATTACHED PAPER:\n{block}")
            if not paper_title:
                paper_title = meta["name"]

    if not paper_id and topic:
        ctx.check_cancel()
        ctx.step("Searching arXiv for the paper")
        canon = _resolve_canonical_paper(topic, allowed_urls)
        if canon:
            paper_id = canon["arxiv_id"]
            paper_title = canon["title"]
            ctx.step(f"Chose arXiv paper: {paper_title[:90]} (arXiv:{paper_id})",
                     detail=f"{canon.get('citations', 0):,} citations")
            by_node.append({"node": "arxiv_researcher", "found": {"links": [canon["url"]], "files": []}})
        else:
            arx_s = tools.arxiv_search(topic, max_results=4)
            _collect_urls(allowed_urls, arx_s)
            if arx_s.get("status") == "ok" and arx_s.get("papers"):
                pick = _pick_paper(arx_s["papers"], topic)
                top_p = arx_s["papers"][pick]
                paper_id = top_p.get("arxiv_id") or ""
                paper_title = top_p.get("title") or topic
                others = "; ".join(p.get("title", "")[:60] for i, p in enumerate(arx_s["papers"]) if i != pick)
                ctx.step(f"Chose arXiv paper: {paper_title[:90]} (arXiv:{paper_id})",
                         detail=f"other candidates: {others}" if others else "")
                by_node.append({"node": "arxiv_researcher", "found": {"links": guards.source_urls(arx_s), "files": []}})
                sections.append(
                    "ARXIV SEARCH RESULTS:\n" + "\n".join(
                        f"- {p['title']} ({p['authors']}, {p['year']}) {p['url']}\n  Abstract: {p['abstract'][:1200]}"
                        for p in arx_s["papers"]
                    )
                )
            if not paper_id and (arx_s.get("status") != "ok" or not attached_files):
                why = " ".join(str(arx_s.get("message") or "no paper found").split())[:200]
                _paper_missing(ctx, f"arXiv search for '{' '.join(topic.split())[:80]}': {why}",
                               enough=bool(attached_files))

    if paper_id:
        ctx.check_cancel()
        ctx.step(f"Reading full sections of arXiv:{paper_id}")
        read_res = tools.arxiv_read_paper(paper_id, query=focus or topic, max_sections=4)
        _collect_urls(allowed_urls, read_res)
        if read_res.get("status") == "ok":
            paper_title = read_res.get("title") or paper_title
            arx_txt = _format_arxiv_sections(read_res)
            _flag_untrusted("arxiv_paper", arx_txt)
            sections.append(f"PAPER FULL SECTIONS:\n{arx_txt}")
        else:
            _paper_missing(ctx, _arxiv_problem(paper_id, read_res), enough=bool(attached_files))
            paper_title = topic or attached_files[0]["name"]     # not the one that is missing

        ctx.check_cancel()
        ctx.step(f"Traversing citation graph for arXiv:{paper_id}")
        cits = tools.arxiv_citations(paper_id, direction="both", max_results=5)
        _collect_urls(allowed_urls, cits)
        sections.append(f"CITATION GRAPH:\n{_format_citations(cits)}")
        by_node.append({"node": "arxiv_researcher", "found": {
            "links": list(dict.fromkeys(guards.source_urls(read_res) + guards.source_urls(cits))), "files": []
        }})

    search_query = paper_title or topic or paper_id
    ctx.step("Searching GitHub implementations")
    gh_text, gh_links = _fetch_top_github_implementation(
        search_query, allowed_urls, ctx, arxiv_id=paper_id, focus=focus
    )
    sections.append(f"GITHUB IMPLEMENTATIONS:\n{gh_text}")
    if gh_links:
        by_node.append({"node": "github_researcher", "found": {"links": gh_links, "files": []}})

    ctx.check_cancel()
    ctx.step("Cross-checking your notes and code")
    notes_res = tools.search_local_notes(search_query, top_k=5)
    code_res = tools.search_my_code(search_query, top_k=5)
    _collect_hits(source_hits, notes_res)
    _collect_hits(source_hits, code_res)
    sections.append(f"MY NOTES:\n{_format_notes_hits(notes_res)}")
    sections.append(f"MY CODE:\n{_format_code_hits(code_res)}")
    if note_files := [h["name"] for h in g._source_hits(notes_res) if h.get("name")]:
        by_node.append({"node": "notes_researcher", "found": {"links": [], "files": list(dict.fromkeys(note_files))}})
    if code_files := [f"{h.get('rel_path') or h.get('name')} :: {h['symbol']}" if h.get("symbol") else h.get("name", "")
                      for h in g._source_hits(code_res)]:
        by_node.append({"node": "code_researcher", "found": {"links": [], "files": list(dict.fromkeys(code_files))}})

    ctx.consume_llm_budget()
    ctx.step("Writing Paper-to-Code Deep Dive brief")
    findings = _fit_sections(sections, 45000)
    user_req = f"Paper-to-Code Deep Dive: {paper_title or search_query}" + (f"\nFocus: {focus}" if focus else "")
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_PAPER_TO_CODE")),
        HumanMessage(f"REQUEST:\n{user_req}\n\n<findings>\n{findings}\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)
    report = _optional_math_check(report, f"derive {user_req}", allowed_urls, ctx, verify_math)
    return {
        "topic": paper_title or search_query,
        "user_prompt": user_req,
        "report": report,
        "summary": f"Paper-to-Code brief for {paper_title or search_query}",
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "attached_files": attached_files,
    }


# ------------------------------------------------------------------ Agent 2: Code vs. Paper Auditor

def run_code_auditor(params: dict, ctx) -> dict:
    project_query = (params.get("project_query") or "").strip()
    ref_topic = (params.get("reference_topic") or "").strip()
    raw_aid = (params.get("arxiv_id") or "").strip()
    file_meta = params.get("file") if isinstance(params.get("file"), dict) else None
    run_sandbox = bool(params.get("run_sandbox_check", True))

    if not project_query and not file_meta:
        raise ValueError("Provide a project/function query in your code index or attach a code/notebook file.")
    if not ref_topic and not raw_aid:
        raise ValueError("Provide a reference paper topic or arXiv ID to audit your code against.")

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    attached_files: list[dict] = []
    sections: list[str] = []

    ctx.check_cancel()
    ctx.step("Retrieving your code")
    if project_query:
        code_res = tools.search_my_code(project_query, top_k=8)
        _collect_hits(source_hits, code_res)
        sections.append(f"USER CODE FROM INDEX ({project_query}):\n{_format_code_hits(code_res)}")
        code_files = [
            f"{h.get('rel_path') or h.get('name')} :: {h['symbol']}" if h.get("symbol") else h.get("name", "")
            for h in g._source_hits(code_res)
        ]
        if code_files:
            uniq_code = list(dict.fromkeys(code_files))
            by_node.append({"node": "code_researcher", "found": {"links": [], "files": uniq_code}})

    if file_meta:
        ctx.step(f"Reading attached code file {file_meta.get('name', 'file')}")
        block, meta = attachments.prepare_document_block(
            _require_uploaded_file(file_meta), 1, query=ref_topic or project_query
        )
        attached_files.append(meta)
        sections.append(f"ATTACHED CODE FILE:\n{block}")

    ref_label = ref_topic or raw_aid
    ref_aid = ""
    ref_title = ""
    if raw_aid:
        parsed = tools._parse_arxiv_id(raw_aid)
        if not parsed:
            raise ValueError(f"Invalid arXiv ID '{raw_aid}'. Pass an ID like '2010.11929'.")
        ref_aid = parsed[1]
        ctx.check_cancel()
        ctx.step(f"Reading reference paper arXiv:{parsed[1]}")
        arx_read = tools.arxiv_read_paper(parsed[1], query=project_query or ref_topic, max_sections=4)
        _collect_urls(allowed_urls, arx_read)
        if arx_read.get("title"):
            ref_title = arx_read["title"]
        arx_txt = _format_arxiv_sections(arx_read)
        _flag_untrusted("audit_arxiv", arx_txt)
        sections.append(f"REFERENCE PAPER:\n{arx_txt}")
        if urls := guards.source_urls(arx_read):
            by_node.append({"node": "arxiv_researcher", "found": {"links": urls, "files": []}})
    else:
        ctx.check_cancel()
        ctx.step("Searching arXiv for reference specification")
        canon = _resolve_canonical_paper(ref_topic, allowed_urls)
        if canon:
            ref_aid = canon["arxiv_id"]
            ref_title = canon["title"]
            ctx.step(f"Chose arXiv paper: {ref_title[:90]} (arXiv:{ref_aid})",
                     detail=f"{canon.get('citations', 0):,} citations")
            arx_read = tools.arxiv_read_paper(ref_aid, query=project_query or ref_topic, max_sections=3)
            _collect_urls(allowed_urls, arx_read)
            if arx_read.get("status") == "ok":
                arx_txt = _format_arxiv_sections(arx_read)
                _flag_untrusted("audit_arxiv", arx_txt)
                sections.append(f"REFERENCE PAPER:\n{arx_txt}")
            by_node.append({"node": "arxiv_researcher", "found": {"links": [canon["url"]], "files": []}})
        else:
            arx_s = tools.arxiv_search(ref_topic, max_results=3)
            _collect_urls(allowed_urls, arx_s)
            if arx_s.get("status") == "ok" and arx_s.get("papers"):
                pick = _pick_paper(arx_s["papers"], ref_topic)
                top_p = arx_s["papers"][pick]
                want = {w.lower() for w in _WORD.findall(ref_topic or "") if w.lower() not in _KW_STOP}
                have = {w.lower() for w in _WORD.findall(str(top_p.get("title") or ""))}
                if len(want) >= 2 and len(want & have) >= 0.8 * len(want):
                    ref_aid = top_p.get("arxiv_id") or ""
                    ref_title = top_p.get("title") or ""
                sections.append(
                    "REFERENCE PAPERS:\n" + "\n".join(
                        f"- {p['title']} ({p['authors']}, {p['year']}) {p['url']}\n  Abstract: {p['abstract'][:1400]}"
                        for p in arx_s["papers"]
                    )
                )
                by_node.append({"node": "arxiv_researcher", "found": {"links": guards.source_urls(arx_s), "files": []}})

    ctx.check_cancel()
    ctx.step("Checking your notes & canonical GitHub reference")
    notes_res = tools.search_local_notes(ref_title or ref_label, top_k=5)
    _collect_hits(source_hits, notes_res)
    sections.append(f"MY NOTES ON REFERENCE:\n{_format_notes_hits(notes_res)}")
    gh_text, gh_links = _fetch_top_github_implementation(
        ref_title or ref_label, allowed_urls, ctx, arxiv_id=ref_aid, focus=project_query or ref_topic
    )
    sections.append(f"CANONICAL GITHUB REFERENCE:\n{gh_text}")
    if gh_links:
        by_node.append({"node": "github_researcher", "found": {"links": gh_links, "files": []}})

    ctx.consume_llm_budget()
    ctx.step("Auditing code against reference specification")
    findings = _fit_sections(sections, 45000)
    target_lbl = project_query or (attached_files[0]["name"] if attached_files else "code")
    user_req = f"Code vs. Paper Audit: `{target_lbl}` against {ref_label}"
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_CODE_AUDITOR")),
        HumanMessage(f"AUDIT TASK:\n{user_req}\n\n<findings>\n{findings}\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)
    if run_sandbox and g.SANDBOX is not None:
        report = _optional_math_check(report, f"derive {user_req}", allowed_urls, ctx, True)

    return {
        "topic": f"Code audit: {target_lbl} vs {ref_label}",
        "user_prompt": user_req,
        "report": report,
        "summary": f"Audited {target_lbl} against {ref_label}",
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "attached_files": attached_files,
    }


# ------------------------------------------------------------------ Agent 3: Flashcard Maker

def run_flashcard_maker(params: dict, ctx) -> dict:
    source_mode = (params.get("source_mode") or "notes").lower()
    topic = (params.get("topic") or "").strip()
    thread_id = (params.get("thread_id") or "").strip()
    raw_aid = (params.get("arxiv_id") or "").strip()
    file_meta = params.get("file") if isinstance(params.get("file"), dict) else None
    count = min(max(int(params.get("count") or 10), 3), 25)
    style = (params.get("style") or "Mixed (Concepts + Derivations + Code)").strip()

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    attached_files: list[dict] = []
    source_blocks: list[str] = []
    label = topic

    ctx.check_cancel()
    if source_mode == "notes":
        if not topic:
            raise ValueError("Enter a topic to build flashcards from your notes and code.")
        ctx.step(f"Searching your notes & code for '{topic}'")
        notes_res = tools.search_local_notes(topic, top_k=10)
        code_res = tools.search_my_code(topic, top_k=5)
        _collect_hits(source_hits, notes_res)
        _collect_hits(source_hits, code_res)
        if not source_hits:
            raise ValueError(f"No matching passages found in your notes or code for '{topic}'.")
        source_blocks.append(f"MY NOTES:\n{_format_notes_hits(notes_res)}")
        source_blocks.append(f"MY CODE:\n{_format_code_hits(code_res)}")
        note_files = list(dict.fromkeys(h["name"] for h in g._source_hits(notes_res) if h.get("name")))
        if note_files:
            by_node.append({"node": "notes_researcher", "found": {"links": [], "files": note_files}})
    elif source_mode == "conversation":
        if not thread_id:
            raise ValueError("Select a conversation thread to generate flashcards from.")
        ctx.step(f"Reading conversation '{thread_id}'")
        graph = g.build_graph(checkpointer=ctx.saver)
        vals = graph.get_state({"configurable": {"thread_id": thread_id}}).values
        msgs = vals.get("messages") or []
        if not msgs:
            raise ValueError(f"Conversation '{thread_id}' has no messages.")
        convo_parts = []
        for m in msgs:
            txt = text_of(m)
            role = "USER" if isinstance(m, HumanMessage) else "ASSISTANT"
            convo_parts.append(f"{role}:\n{txt}")
            url_src = g._typed_of(m) if isinstance(m, HumanMessage) else txt
            for u in guards.find_urls(url_src):
                clean_u = u.rstrip(".,;:!?)")
                if clean_u not in allowed_urls:
                    allowed_urls.append(clean_u)
        source_blocks.append("\n\n".join(convo_parts)[:36000])
        label = topic or vals.get("topic") or thread_id
    elif source_mode == "file":
        if not file_meta:
            raise ValueError("Upload a document or code file to build flashcards from.")
        ctx.step(f"Extracting {file_meta.get('name', 'attached file')}")
        block, meta = attachments.prepare_document_block(_require_uploaded_file(file_meta), 1, query=topic)
        attached_files.append(meta)
        source_blocks.append(block)
        label = topic or meta["name"]
    elif source_mode == "arxiv":
        parsed = tools._parse_arxiv_id(raw_aid)
        if not parsed:
            raise ValueError(f"Invalid arXiv ID '{raw_aid}'. Pass an ID like '2210.02747'.")
        ctx.step(f"Reading arXiv:{parsed[1]}")
        arx_read = tools.arxiv_read_paper(parsed[1], query=topic, max_sections=5)
        if arx_read.get("status") != "ok":
            raise ValueError(arx_read.get("message") or f"Could not read arXiv:{parsed[1]}")
        _collect_urls(allowed_urls, arx_read)
        arx_txt = _format_arxiv_sections(arx_read)
        _flag_untrusted("flashcard_arxiv", arx_txt)
        source_blocks.append(arx_txt)
        by_node.append({"node": "arxiv_researcher", "found": {"links": guards.source_urls(arx_read), "files": []}})
        label = topic or arx_read.get("title") or f"arXiv:{parsed[1]}"
    else:
        raise ValueError(f"Unsupported source_mode '{source_mode}'.")

    ctx.step(f"Generating {count} spaced-repetition flashcards")
    material = _fit_sections(source_blocks, 40000)
    deck_title, clean_cards = _generate_flashcards(material, label, count, style, allowed_urls, ctx)
    if not clean_cards:
        raise RuntimeError("Flashcard generator returned no usable flashcards.")

    md_lines = [
        f"## Flashcard Deck: {deck_title}",
        "",
        f"Generated **{len(clean_cards)}** flashcards ({style}) from `{source_mode}`.",
        "",
    ]
    for i, c in enumerate(clean_cards, 1):
        ref_str = f" · *{c['source_ref']}*" if c["source_ref"] else ""
        md_lines += [
            f"### Card {i} ({c['category']}{ref_str})",
            f"**Q:** {c['question']}",
            "",
            f"**A:** {c['answer']}",
            "",
        ]
    report = "\n".join(md_lines).strip()
    return {
        "topic": deck_title,
        "user_prompt": f"Make {len(clean_cards)} flashcards for: {label} ({source_mode}, {style})",
        "report": report,
        "summary": f"{len(clean_cards)} flashcards generated for {deck_title}",
        "flashcards": clean_cards,
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "attached_files": attached_files,
        "artifacts": {"deck_title": deck_title, "source_mode": source_mode, "style": style},
    }


# ------------------------------------------------------------------ Agent 4 (#1): Literature & Gap Radar

def run_literature_radar(params: dict, ctx) -> dict:
    raw_topics = str(params.get("topics") or "")
    topics = [t.strip() for t in re.split(r"[\n,;]+", raw_topics) if t.strip()][:5]
    if not topics:
        raise ValueError("Enter 1 to 5 ML topics (comma- or newline-separated) to scan.")
    use_web = bool(params.get("use_web", True))

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    sections: list[str] = []

    for topic in topics:
        ctx.check_cancel()
        ctx.step(f"Scanning arXiv & notes for '{topic}'")
        arx = tools.arxiv_search(topic, max_results=4)
        _collect_urls(allowed_urls, arx)
        arx_urls = guards.source_urls(arx)
        t_blocks = [f"### Topic: {topic}"]
        if arx.get("status") == "ok" and arx.get("papers"):
            t_blocks.append(
                "arXiv papers:\n" + "\n".join(
                    f"- {p['title']} ({p['authors']}, {p['year']}, {p.get('updated') or ''}) {p['url']}\n"
                    f"  Abstract: {p['abstract'][:1000]}"
                    for p in arx["papers"]
                )
            )
            top_aid = arx["papers"][0].get("arxiv_id")
            if top_aid:
                cits = tools.arxiv_citations(top_aid, direction="citations", max_results=3)
                _collect_urls(allowed_urls, cits)
                arx_urls = list(dict.fromkeys(arx_urls + guards.source_urls(cits)))
                t_blocks.append(f"Recent citing follow-ups:\n{_format_citations(cits)}")
        if arx_urls:
            by_node.append({"node": "arxiv_researcher", "found": {"links": arx_urls, "files": []}})

        if use_web and websearch.available():
            ctx.check_cancel()
            if not _try_budget(ctx, reserve=1):        # a grounded search is a model call; keep 1 for the digest
                ctx.step(f"Skipped /web for '{topic}'", status="error", detail="model-call budget reserved")
                web_ok = False
            else:
                web_ok = True
                ctx.step(f"Checking allowlisted /web venues for '{topic}'")
        else:
            web_ok = False
        if web_ok:
            try:
                w_text, w_urls, _ = websearch.search(topic)
                for u in w_urls:
                    if u not in allowed_urls:
                        allowed_urls.append(u)
                if w_urls:
                    by_node.append({"node": "web_researcher", "found": {"links": w_urls, "files": []}})
                _flag_untrusted("radar_web", w_text)
                t_blocks.append(f"Allowlisted web venues:\n{w_text[:3500]}")
            except Exception as e:
                t_blocks.append(f"(web search skipped: {type(e).__name__})")

        notes = tools.search_local_notes(topic, top_k=4)
        _collect_hits(source_hits, notes)
        t_blocks.append(f"Existing user notes:\n{_format_notes_hits(notes)}")
        if n_files := list(dict.fromkeys(h["name"] for h in g._source_hits(notes) if h.get("name"))):
            by_node.append({"node": "notes_researcher", "found": {"links": [], "files": n_files}})
        sections.append("\n\n".join(t_blocks))

    ctx.consume_llm_budget()
    ctx.step("Synthesizing Literature & Gap Radar digest")
    label = ", ".join(topics)
    user_req = f"Literature & Gap Radar for: {label}"
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_LITERATURE_RADAR")),
        HumanMessage(f"TOPICS: {label}\n\n<findings>\n" + _fit_sections(sections, 45000) + "\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)
    return {
        "topic": f"Radar: {label}"[:100],
        "user_prompt": user_req,
        "report": report,
        "summary": f"Literature & Gap Radar across {len(topics)} topic(s)",
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
    }


# ------------------------------------------------------------------ Agent 5 (#2): Paper Comparator / Ablation Matrix

def run_paper_comparator(params: dict, ctx) -> dict:
    raw_ids = [x.strip() for x in re.split(r"[\s,;]+", str(params.get("arxiv_ids") or "")) if x.strip()]
    files = [f for f in (params.get("files") or []) if isinstance(f, dict) and f.get("path")]
    axes = (params.get("axes") or "training objective, assumptions, complexity, empirical ablations").strip()
    verify_math = bool(params.get("verify_math", True))

    parsed_ids: list[str] = []
    for raw in raw_ids:
        p = tools._parse_arxiv_id(raw)
        if not p:
            raise ValueError(
                f"Invalid arXiv ID '{raw}'. Pass arXiv IDs like '2210.02747, 2006.11239' (arbitrary URLs are blocked)."
            )
        if p[1] not in parsed_ids:
            parsed_ids.append(p[1])

    if len(parsed_ids) + len(files) < 2:
        raise ValueError("Provide at least 2 papers to compare (arXiv IDs and/or uploaded PDFs, up to 4 total).")
    if len(parsed_ids) + len(files) > 4:
        raise ValueError("Compare at most 4 papers at once so each paper is read thoroughly.")

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    attached_files: list[dict] = []
    sections: list[str] = []
    titles: list[str] = []

    def enough_with(still_to_read: int) -> bool:                    # titles: only the papers that were read
        return len(titles) + still_to_read >= 2

    for n, aid in enumerate(parsed_ids, 1):
        ctx.check_cancel()
        ctx.step(f"Reading full sections of arXiv:{aid}")
        read_res = tools.arxiv_read_paper(aid, query=axes, max_sections=3)
        if read_res.get("status") != "ok":
            _paper_missing(ctx, _arxiv_problem(aid, read_res), enough_with(len(parsed_ids) - n + len(files)))
            continue
        _collect_urls(allowed_urls, read_res)
        cits = tools.arxiv_citations(aid, direction="both", max_results=2)
        _collect_urls(allowed_urls, cits)
        arx_txt = _format_arxiv_sections(read_res)
        _flag_untrusted(f"compare_{aid}", arx_txt)
        titles.append(read_res.get("title") or f"arXiv:{aid}")
        sections.append(f"=== PAPER arXiv:{aid} ===\n{arx_txt}\n\n{_format_citations(cits)}")

    if allowed_urls:
        by_node.append({"node": "arxiv_researcher", "found": {"links": list(allowed_urls), "files": []}})

    for idx, fmeta in enumerate(files, 1):
        ctx.check_cancel()
        ctx.step(f"Reading attached paper {fmeta.get('name', 'document')}")
        if read := _read_attached(ctx, fmeta, idx, axes, optional=enough_with(len(files) - idx)):
            block, meta = read
            attached_files.append(meta)
            titles.append(meta["name"])
            sections.append(f"=== ATTACHED PAPER {idx}: {meta['name']} ===\n{block}")

    ctx.check_cancel()
    ctx.step("Checking your notes for related comparisons")
    notes = tools.search_local_notes(" ".join(titles[:3])[:200], top_k=4)
    _collect_hits(source_hits, notes)
    if source_hits:
        sections.append(f"MY NOTES:\n{_format_notes_hits(notes)}")
        n_files = list(dict.fromkeys(h["name"] for h in source_hits if h.get("name")))
        if n_files:
            by_node.append({"node": "notes_researcher", "found": {"links": [], "files": n_files}})

    ctx.consume_llm_budget()
    ctx.step("Writing side-by-side Paper Comparison & Ablation Matrix")
    comp_title = " vs ".join(t[:36] for t in titles)
    user_req = f"Compare papers: {comp_title}\nComparison axes: {axes}"
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_PAPER_COMPARATOR")),
        # fair share per paper: a long attached PDF can no longer push later papers out of the model's input
        HumanMessage(f"COMPARISON TASK:\n{user_req}\n\n<findings>\n" + _fit_sections(sections, 46000)
                     + "\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)
    report = _optional_math_check(report, f"derive {user_req}", allowed_urls, ctx, verify_math)
    return {
        "topic": f"Compare: {comp_title}"[:100],
        "user_prompt": user_req,
        "report": report,
        "summary": f"Compared {len(titles)} papers across {axes[:80]}",
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "attached_files": attached_files,
    }


# ------------------------------------------------------------------ Agent 6 (#5): Weak-Spot Tutor

def run_weak_spot_tutor(params: dict, ctx) -> dict:
    max_cards = min(max(int(params.get("max_cards") or 6), 2), 12)
    topic_filter = (params.get("topic_filter") or "").strip()
    make_remedial = bool(params.get("make_remedial_cards", True))

    ctx.check_cancel()
    ctx.step("Inspecting your Review history for weak spots")
    weak = study.weak_cards(ctx.study_conn, limit=max_cards, search=topic_filter, only_struggling=True)
    if not weak:
        msg = (f"No struggling Review cards matched '{topic_filter}' (none lapsed or graded again/hard)."
               if topic_filter else
               "No weak spots yet: no Review card has lapsed or been graded again/hard. Review some cards first.")
        raise ValueError(msg)

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    card_lines = []
    topics_seen: list[str] = []
    for i, c in enumerate(weak, 1):
        src = study.brief_of(ctx.study_conn, c)
        t_lbl = src.get("topic") or c["thread_id"]
        if t_lbl not in topics_seen:
            topics_seen.append(t_lbl)
        ans_preview = f"\n  Stored answer: {c['answer'][:500]}" if c.get("answer") else ""
        card_lines.append(
            f"{i}. [{t_lbl} | lapses={c['lapses']}, ease={c['ease']}, reps={c['reps']}] {c['question']}{ans_preview}"
        )

    query_str = topic_filter or " ".join(topics_seen[:3])[:180] or weak[0]["question"][:120]
    ctx.check_cancel()
    ctx.step("Gathering fresh notes & YouTube lecture explanations")
    notes = tools.search_local_notes(query_str, top_k=6)
    _collect_hits(source_hits, notes)
    if n_files := list(dict.fromkeys(h["name"] for h in source_hits if h.get("name"))):
        by_node.append({"node": "notes_researcher", "found": {"links": [], "files": n_files}})

    yt_block = "(no lecture videos searched)"
    yt = tools.youtube_search(f"{query_str} intuition explained lecture", max_results=3)
    _collect_urls(allowed_urls, yt)
    if yt.get("status") == "ok" and yt.get("videos"):
        vids = yt["videos"]
        yt_links = [v["url"] for v in vids if v.get("url")]
        yt_lines = [f"- {v['title']} ({v['channel']}) {v['url']}: {v['description'][:250]}" for v in vids]
        top_vid = vids[0].get("video_id")
        if top_vid:
            tr = tools.youtube_transcript(top_vid, query=query_str, max_segments=4)
            _collect_urls(allowed_urls, tr)
            if tr.get("status") == "ok" and tr.get("segments"):
                for seg in tr["segments"]:
                    yt_lines.append(f"  [{seg['timestamp']}] ({seg['url']}): {seg['text']}")
                    if seg.get("url") and seg["url"] not in yt_links:
                        yt_links.append(seg["url"])
        yt_block = "\n".join(yt_lines)
        by_node.append({"node": "youtube_researcher", "found": {"links": yt_links, "files": []}})

    findings = _fit_sections([
        f"WEAK REVIEW CARDS ({len(weak)}):\n" + "\n".join(card_lines),
        f"MATCHING USER NOTES:\n{_format_notes_hits(notes)}",
        f"LECTURE VIDEOS & TIMESTAMPS:\n{yt_block}",
    ], 45000)

    ctx.consume_llm_budget()
    ctx.step("Writing targeted remedial lesson")
    title_lbl = topic_filter or (topics_seen[0] if topics_seen else "Review weak spots")
    user_req = f"Weak-Spot Tutor session for {len(weak)} cards ({title_lbl})"
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_WEAK_SPOT_TUTOR")),
        HumanMessage(f"TASK:\n{user_req}\n\n<findings>\n{findings}\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)

    remedial_cards: list[dict] = []
    if make_remedial:
        ctx.step("Creating cleaner remedial flashcards")
        _, remedial_cards = _generate_flashcards(
            material=_fit_sections([report, findings], 30000),
            label=f"Remedial: {title_lbl}",
            count=min(max(len(weak), 4), 8),
            style="Conceptual & Intuition + Key Derivations",
            allowed_urls=allowed_urls,
            ctx=ctx,
        )

    return {
        "topic": f"Weak-Spot Tutor: {title_lbl}"[:100],
        "user_prompt": user_req,
        "report": report,
        "summary": f"Diagnosed {len(weak)} weak cards" + (f" & created {len(remedial_cards)} remedial cards"
                                                           if remedial_cards else ""),
        "flashcards": remedial_cards,
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "artifacts": {"weak_cards_analyzed": len(weak), "deck_title": f"Remedial {title_lbl}"},
    }


# ------------------------------------------------------------------ Agent 7 (#6): Lecture-to-Notes Synthesizer

def run_lecture_notes(params: dict, ctx) -> dict:
    raw_video = (params.get("video_query") or "").strip()
    notes_topic = (params.get("notes_topic") or "").strip()
    make_cards = bool(params.get("make_flashcards", True))

    if not raw_video:
        raise ValueError("Enter a YouTube video ID, YouTube link, or lecture search query.")

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []

    vid = ""
    video_title = notes_topic or raw_video
    video_meta_block = ""

    if tools._YT_ID.match(raw_video):
        vid = raw_video
    elif m := tools._YT_URL_ID.search(raw_video):
        if not tools._is_youtube_https(raw_video) and not raw_video.lower().startswith("https://youtu.be/"):
            raise ValueError("Only https://youtube.com or https://youtu.be links are allowed (arbitrary URLs blocked).")
        vid = m[1]
    elif re.match(r"^https?://", raw_video, re.I):
        raise ValueError("Only https://youtube.com or https://youtu.be links (or search keywords) are allowed.")
    else:
        ctx.check_cancel()
        ctx.step(f"Searching YouTube for '{raw_video}'")
        yt = tools.youtube_search(raw_video, max_results=4)
        _collect_urls(allowed_urls, yt)
        if yt.get("status") != "ok" or not yt.get("videos"):
            raise ValueError(yt.get("message") or f"No YouTube lectures found for '{raw_video}'.")
        top = yt["videos"][0]
        vid = top["video_id"]
        video_title = top["title"]
        others = "; ".join(v.get("title", "")[:50] for v in yt["videos"][1:4])
        ctx.step(f"Chose lecture: {video_title[:80]} ({top.get('channel', '')})",
                 detail=f"other candidates: {others}" if others else "")
        video_meta_block = (
            f"Title: {top['title']}\nChannel: {top['channel']}\nPublished: {top['published']}\n"
            f"URL: {top['url']}\nDescription: {top['description']}"
        )

    canonical_url = f"https://www.youtube.com/watch?v={vid}"
    if canonical_url not in allowed_urls:
        allowed_urls.append(canonical_url)

    ctx.check_cancel()
    ctx.step(f"Fetching timestamped transcript for video {vid}")
    tr = tools.youtube_transcript(vid, query=notes_topic, max_segments=8)
    _collect_urls(allowed_urls, tr)
    yt_links = [canonical_url]
    if tr.get("status") == "ok" and tr.get("segments"):
        seg_lines = [f"[{s['timestamp']}] {s['url']}\n{s['text']}" for s in tr["segments"]]
        for s in tr["segments"]:
            if s.get("url") and s["url"] not in yt_links:
                yt_links.append(s["url"])
        transcript_block = "\n\n".join(seg_lines)
        _flag_untrusted("lecture_transcript", transcript_block)
    else:
        # Without the lecture's words the notes (and flashcards bound for Review) could only be invented from
        # the title: stop with a clear reason instead.
        raise ValueError(
            f"No usable captions for video {vid} ({tr.get('message', 'no captions')}). Lecture notes need the "
            "transcript, so nothing was generated. Try another video of the same lecture."
        )
    by_node.append({"node": "youtube_researcher", "found": {"links": yt_links, "files": []}})

    ctx.check_cancel()
    ctx.step("Cross-linking lecture with your local notes")
    notes_q = notes_topic or video_title
    notes = tools.search_local_notes(notes_q, top_k=5)
    _collect_hits(source_hits, notes)
    if n_files := list(dict.fromkeys(h["name"] for h in source_hits if h.get("name"))):
        by_node.append({"node": "notes_researcher", "found": {"links": [], "files": n_files}})

    findings = _fit_sections([
        f"VIDEO METADATA:\n{video_meta_block or f'URL: {canonical_url}'}",
        f"TIMESTAMPED TRANSCRIPT SEGMENTS:\n{transcript_block}",
        f"MATCHING USER NOTES:\n{_format_notes_hits(notes)}",
    ], 45000)
    ctx.consume_llm_budget()
    ctx.step("Synthesizing structured Lecture Notes")
    user_req = f"Lecture-to-Notes: {video_title}"
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_LECTURE_NOTES")),
        HumanMessage(f"LECTURE:\n{user_req}\n\n<findings>\n{findings}\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)

    cards: list[dict] = []
    if make_cards:
        ctx.step("Generating flashcards from lecture notes")
        _, cards = _generate_flashcards(
            material=report,
            label=f"Lecture: {video_title}",
            count=6,
            style="Mixed (Concepts + Derivations)",
            allowed_urls=allowed_urls,
            ctx=ctx,
        )

    return {
        "topic": f"Lecture notes: {video_title}"[:100],
        "user_prompt": user_req,
        "report": report,
        "summary": f"Structured notes for {video_title}" + (f" + {len(cards)} flashcards" if cards else ""),
        "flashcards": cards,
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "artifacts": {"video_id": vid, "deck_title": f"Lecture {video_title[:40]}"},
    }


# ------------------------------------------------------------------ Agent 8 (#7): Deep Fact & Math Verifier

def run_deep_verifier(params: dict, ctx) -> dict:
    source_mode = (params.get("source_mode") or "conversation").lower()
    thread_id = (params.get("thread_id") or "").strip()
    file_meta = params.get("file") if isinstance(params.get("file"), dict) else None
    read_url = (params.get("read_url") or "").strip()
    focus = (params.get("focus") or "").strip()

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    attached_files: list[dict] = []
    target_text = ""
    target_label = ""

    ctx.check_cancel()
    if source_mode == "conversation":
        if not thread_id:
            raise ValueError("Choose a conversation thread to verify.")
        ctx.step(f"Loading latest reply from '{thread_id}'")
        graph = g.build_graph(checkpointer=ctx.saver)
        vals = graph.get_state({"configurable": {"thread_id": thread_id}}).values
        msgs = vals.get("messages") or []
        ai_msgs = [m for m in msgs if not isinstance(m, HumanMessage)]
        if not ai_msgs:
            raise ValueError(f"Conversation '{thread_id}' has no assistant reply to verify.")
        target_text = text_of(ai_msgs[-1])
        target_label = vals.get("topic") or thread_id
        for u in guards.find_urls(target_text):
            cu = u.rstrip(".,;:!?)")
            if cu not in allowed_urls:
                allowed_urls.append(cu)
    elif source_mode == "file":
        if not file_meta:
            raise ValueError("Upload a document (PDF/DOCX/MD/TEX) to verify.")
        ctx.step(f"Reading attached file {file_meta.get('name', 'document')}")
        block, meta = attachments.prepare_document_block(_require_uploaded_file(file_meta), 1, query=focus)
        attached_files.append(meta)
        target_text = block
        target_label = meta["name"]
    elif source_mode == "read_url":
        if not read_url:
            raise ValueError("Enter an https:// article or arXiv URL to read and verify.")
        ctx.step("Fetching user-typed URL safely (DNS-pinned HTTPS)")
        page = urlreader.read(read_url)               # strict HTTPS + public IP + DNS pinning
        target_text = f"Title: {page['title']}\nURL: {page['url']}\n\n{page['text'][:24000]}"
        target_label = page["title"] or page["url"]
        allowed_urls.append(page["url"])
        _flag_untrusted("verify_url", target_text)
    else:
        raise ValueError(f"Unsupported source_mode '{source_mode}'.")

    ctx.consume_llm_budget()
    ctx.step("Extracting atomic factual & mathematical claims")
    extracted = _invoke(ctx, structured(MAIN_LLM, ClaimList), [
        SystemMessage(prompt("AGENT_DEEP_VERIFIER_CLAIMS", n=8)),
        HumanMessage(
            (f"Focus: {focus}\n\n" if focus else "")
            + f"<target_text>\n{target_text[:28000]}\n</target_text>"
        ),
    ])
    claims = (extracted.claims or [])[:8]

    # Evidence for EVERY extracted claim (not just the first few), so no verdict rests on the model's memory alone
    evidence_blocks: list[str] = []
    by_query: dict[str, str] = {}
    ctx.step(f"Checking {len(claims)} claims against notes & arXiv")
    for i, cl in enumerate(claims, 1):
        ctx.check_cancel()
        q = (cl.search_query or cl.claim)[:160].strip()
        if not q:
            evidence_blocks.append(f"CLAIM {i}: {cl.claim}\n(no evidence retrieved: empty search query)")
            continue
        if q.lower() not in by_query:
            notes = tools.search_local_notes(q, top_k=3)
            _collect_hits(source_hits, notes)
            arx = tools.arxiv_search(q, max_results=2)
            _collect_urls(allowed_urls, arx)
            arx_lines = "\n".join(
                f"- {p['title']} ({p['year']}) {p['url']}: {p['abstract'][:600]}"
                for p in (arx.get("papers") or [])
            ) or "(no arXiv match)"
            by_query[q.lower()] = f"Notes:\n{_format_notes_hits(notes)}\narXiv:\n{arx_lines}"
        evidence_blocks.append(f"CLAIM {i}: {cl.claim}\n{by_query[q.lower()]}")

    if source_hits:
        n_files = list(dict.fromkeys(h["name"] for h in source_hits if h.get("name")))
        if n_files:
            by_node.append({"node": "notes_researcher", "found": {"links": [], "files": n_files}})
    if arx_only := [u for u in allowed_urls if "arxiv.org" in u]:
        by_node.append({"node": "arxiv_researcher", "found": {"links": arx_only, "files": []}})

    math_evidence = "(no SymPy check run)"
    if (g.SANDBOX is not None and g.wants_math_check(target_text, f"derive {focus}")
            and _try_budget(ctx, reserve=1)):         # keep one call for the verdict report
        ctx.check_cancel()
        ctx.step("Independently re-deriving equations with SymPy")
        try:
            srun = g.SANDBOX.run(g.MATH_CHECK_PROMPT, f"<text>\n{target_text[:g.MAX_MATH_TEXT]}\n</text>")
            checks = g.parse_checks(f"{srun.output}\n{srun.prose}")
            if checks and srun.code:
                math_evidence = g.math_section(checks)
        except Exception as e:
            math_evidence = f"(SymPy check failed: {type(e).__name__})"

    ctx.consume_llm_budget()
    ctx.step("Writing claim-by-claim verification verdict table")
    user_req = f"Deep Fact & Math Verification: {target_label}"
    claims_txt = "\n".join(f"{i}. {c.claim}" for i, c in enumerate(claims, 1)) or "(evaluate main claims)"
    evidence_txt = _fit_sections([*evidence_blocks, f"SYMPY MATH VERIFICATION:\n{math_evidence}"], 28000)
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_DEEP_VERIFIER")),
        HumanMessage(
            f"TARGET: {target_label}\n\nCLAIMS:\n{claims_txt}\n\n"
            f"<target_text>\n{target_text[:18000]}\n</target_text>\n\n"
            f"<evidence>\n{evidence_txt[:28000]}\n</evidence>"
        ),
    ])
    report = _scrub(text_of(reply), allowed_urls)
    return {
        "topic": f"Fact check: {target_label}"[:100],
        "user_prompt": user_req,
        "report": report,
        "summary": f"Verified {len(claims)} claims for {target_label}",
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
        "attached_files": attached_files,
        "artifacts": {"claims_checked": len(claims)},
    }


# ------------------------------------------------------------ Agent 9 (#8): Minimal Repro & Sanity-Check Blueprint

def run_repro_blueprint(params: dict, ctx) -> dict:
    algorithm = (params.get("algorithm") or "").strip()
    raw_aid = (params.get("arxiv_id") or "").strip()
    run_sandbox = bool(params.get("run_sandbox_test", True))

    if not algorithm and not raw_aid:
        raise ValueError("Enter an algorithm/module name (e.g. 'RoPE', 'DDIM sampler', 'LoRA') or an arXiv ID.")

    allowed_urls: list[str] = []
    source_hits: list[dict] = []
    by_node: list[dict] = []
    sections: list[str] = []
    paper_id = ""
    paper_title = ""
    label = algorithm

    if raw_aid:
        parsed = tools._parse_arxiv_id(raw_aid)
        if not parsed:
            raise ValueError(
                f"Invalid arXiv ID '{raw_aid}'. Pass an ID like '2104.09864' (arbitrary URLs are blocked)."
            )
        paper_id = parsed[1]
    elif algorithm:
        ctx.check_cancel()
        ctx.step(f"Searching arXiv for '{algorithm}'")
        canon = _resolve_canonical_paper(algorithm, allowed_urls)
        if canon:
            paper_id = canon["arxiv_id"]
            paper_title = canon["title"]
            ctx.step(f"Chose arXiv paper: {paper_title[:90]} (arXiv:{paper_id})",
                     detail=f"{canon.get('citations', 0):,} citations")
        else:
            arx_s = tools.arxiv_search(algorithm, max_results=3)
            _collect_urls(allowed_urls, arx_s)
            if arx_s.get("status") == "ok" and arx_s.get("papers"):
                pick = _pick_paper(arx_s["papers"], algorithm)
                paper_id = arx_s["papers"][pick].get("arxiv_id") or ""
                paper_title = arx_s["papers"][pick].get("title") or ""
                others = "; ".join(p.get("title", "")[:60] for i, p in enumerate(arx_s["papers"]) if i != pick)
                ctx.step(f"Chose arXiv paper: {paper_title[:90]} (arXiv:{paper_id})",
                         detail=f"other candidates: {others}" if others else "")
                sections.append(
                    "ARXIV PAPERS:\n" + "\n".join(
                        f"- {p['title']} ({p['year']}) {p['url']}: {p['abstract'][:1000]}" for p in arx_s["papers"]
                    )
                )

    if paper_id:
        ctx.check_cancel()
        ctx.step(f"Reading algorithm specification from arXiv:{paper_id}")
        read_res = tools.arxiv_read_paper(paper_id, query=algorithm or "algorithm method equation", max_sections=3)
        _collect_urls(allowed_urls, read_res)
        arx_txt = _format_arxiv_sections(read_res)
        _flag_untrusted("repro_arxiv", arx_txt)
        sections.append(f"PAPER SPECIFICATION:\n{arx_txt}")
        if read_res.get("title"):
            paper_title = read_res["title"]
        if not label:
            label = paper_title or f"arXiv:{paper_id}"
        if arx_urls := [u for u in allowed_urls if "arxiv.org" in u]:
            by_node.append({"node": "arxiv_researcher", "found": {"links": arx_urls, "files": []}})

    ctx.step("Finding canonical GitHub reference implementation")
    gh_query = paper_title or label
    gh_text, gh_links = _fetch_top_github_implementation(
        gh_query, allowed_urls, ctx, arxiv_id=paper_id, focus=algorithm
    )
    sections.append(f"GITHUB REFERENCE:\n{gh_text}")
    if gh_links:
        by_node.append({"node": "github_researcher", "found": {"links": gh_links, "files": []}})

    ctx.check_cancel()
    ctx.step("Checking your notes & code for existing building blocks")
    notes = tools.search_local_notes(label, top_k=4)
    code = tools.search_my_code(label, top_k=4)
    _collect_hits(source_hits, notes)
    _collect_hits(source_hits, code)
    sections.append(f"MY NOTES:\n{_format_notes_hits(notes)}")
    sections.append(f"MY CODE:\n{_format_code_hits(code)}")

    if run_sandbox and g.SANDBOX is not None and _try_budget(ctx, reserve=1):
        ctx.check_cancel()
        ctx.step("Running deterministic NumPy/SymPy toy sanity test in hosted sandbox")
        sbx_txt, _ = g.python_check(
            f"Write a tiny deterministic NumPy/SymPy sanity check for '{label}' verifying key tensor shapes, "
            "numerical stability, and an invariance or closed-form edge case.",
            _fit_sections(sections, 10000),
        )
        sections.append(f"HOSTED SANDBOX SANITY TEST:\n{sbx_txt}")
    findings = _fit_sections(sections, 45000)

    ctx.consume_llm_budget()
    ctx.step("Writing Minimal PyTorch Reproduction Blueprint")
    user_req = f"Minimal Repro & Sanity-Check Blueprint: {label}"
    reply = _invoke(ctx, MAIN_LLM, [
        SystemMessage(prompt("AGENT_REPRO_BLUEPRINT")),
        HumanMessage(f"BLUEPRINT REQUEST:\n{user_req}\n\n<findings>\n{findings}\n</findings>"),
    ])
    report = _scrub(text_of(reply), allowed_urls)
    return {
        "topic": f"Repro blueprint: {label}"[:100],
        "user_prompt": user_req,
        "report": report,
        "summary": f"Minimal PyTorch blueprint & sanity checks for {label}",
        "allowed_urls": allowed_urls,
        "source_hits": source_hits,
        "by_node": by_node,
    }


AGENTS: dict[str, AgentSpec] = {
    "paper_to_code": AgentSpec(
        id="paper_to_code",
        name="Paper-to-Code Deep Dive",
        icon="📄",
        description="Reads an arXiv paper or attached PDF, pulls its GitHub implementation and citation graph, "
                    "maps equations to code & your notes, and verifies derivations with SymPy.",
        runner=run_paper_to_code,
        max_llm_calls=6,
    ),
    "code_auditor": AgentSpec(
        id="code_auditor",
        name="Code vs. Paper Auditor",
        icon="🔍",
        description="Compares your local code (from your code index or an uploaded file) line-by-line against "
                    "the reference paper & canonical GitHub repo to flag subtle ML bugs and gaps.",
        runner=run_code_auditor,
        max_llm_calls=6,
    ),
    "flashcard_maker": AgentSpec(
        id="flashcard_maker",
        name="Flashcard Maker",
        icon="🃏",
        description="Creates atomic LaTeX Q&A flashcards from your notes/code, an existing conversation, "
                    "an attached file, or an arXiv paper — adds them directly to Review and exports Anki TSV.",
        runner=run_flashcard_maker,
        max_llm_calls=4,
    ),
    "literature_radar": AgentSpec(
        id="literature_radar",
        name="Literature & Gap Radar",
        icon="📡",
        description="Scans recent arXiv papers, citing follow-ups, and allowlisted /web venues across a topic list, "
                    "diffing against your Chroma notes to surface what's new and what's missing.",
        runner=run_literature_radar,
        max_llm_calls=6,
    ),
    "paper_comparator": AgentSpec(
        id="paper_comparator",
        name="Paper Comparator & Ablation Matrix",
        icon="⚖️",
        description="Deep-reads 2–4 papers (arXiv IDs and/or attached PDFs) and builds a side-by-side matrix of "
                    "objectives, assumptions, ablations, contradictions, and SymPy-checked reductions.",
        runner=run_paper_comparator,
        max_llm_calls=6,
    ),
    "weak_spot_tutor": AgentSpec(
        id="weak_spot_tutor",
        name="Weak-Spot Tutor",
        icon="🩺",
        description="Inspects your highest-lapse Review cards, gathers fresh notes and timestamped YouTube lecture "
                    "explanations, writes a targeted remedial lesson, and generates cleaner flashcards.",
        runner=run_weak_spot_tutor,
        max_llm_calls=6,
    ),
    "lecture_notes": AgentSpec(
        id="lecture_notes",
        name="Lecture-to-Notes Synthesizer",
        icon="🎬",
        description="Turns a YouTube ML lecture into structured Markdown + LaTeX notes with clickable &t=…s "
                    "timestamps, cross-linked with your local notes and optional Review flashcards.",
        runner=run_lecture_notes,
        max_llm_calls=5,
    ),
    "deep_verifier": AgentSpec(
        id="deep_verifier",
        name="Deep Fact & Math Verifier",
        icon="🔬",
        description="Decomposes a conversation brief, attached draft, or user-typed HTTPS article into atomic claims, "
                    "verifies them against arXiv, your notes, and SymPy, and outputs a claim-by-claim verdict table.",
        runner=run_deep_verifier,
        max_llm_calls=6,
    ),
    "repro_blueprint": AgentSpec(
        id="repro_blueprint",
        name="Minimal Repro & Sanity-Check Blueprint",
        icon="🧪",
        description="Reads paper equations and GitHub reference code, runs a deterministic NumPy/SymPy toy sanity "
                    "check in the hosted sandbox, and produces a clean PyTorch blueprint + unit-test checklist.",
        runner=run_repro_blueprint,
        max_llm_calls=6,
    ),
}
