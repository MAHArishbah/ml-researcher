import base64
import contextlib
import html
import json
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import lxml.etree
import requests

try:
    from youtube_transcript_api import YouTubeTranscriptApi as _YouTubeTranscriptApi
except ImportError:
    _YouTubeTranscriptApi = None

from . import codeindex, expand, hybrid, urlreader, vectordb
from .config import GITHUB_TOKEN, MULTI_QUERY, NEIGHBOR_HITS, VECTOR_BACKEND, YOUTUBE_API_KEY
from .lazy import lazy

arxiv = lazy("arxiv")

_CLEAN_ARXIV_ID = re.compile(r"^(?:arxiv:)?((?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?)$", re.IGNORECASE)
_ARXIV_URL_ID = re.compile(r"arxiv\.org/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?)", re.IGNORECASE)
_REPO_NAME = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YT_URL_ID = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})")


ARXIV_API_GAP_S = 3.0      # arXiv API terms of use: no more than one request every 3 seconds
S2_GAP_S = 1.1             # Semantic Scholar's shared unauthenticated pool rejects bursts (HTTP 429)
YOUTUBE_GAP_S = 1.0        # space back-to-back YouTube transcript fetches gently
_pace_lock = threading.Lock()
_next_slot: dict[str, float] = {}


def _pace(api: str, gap: float) -> None:
    """Space calls to one external API at least `gap` seconds apart within this process (threads included).
    A single call (the usual chat turn) never waits; back-to-back agent calls are spread out."""
    with _pace_lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(api, 0.0))
        _next_slot[api] = slot + gap
    if slot > now:
        time.sleep(slot - now)


def _parse_arxiv_id(raw: str) -> tuple[str, str] | None:
    """Validate and normalise an arXiv ID (or canonical arxiv.org link) -> (versioned_id, base_id), else None."""
    s = (raw or "").strip()
    m = _CLEAN_ARXIV_ID.match(s) or _ARXIV_URL_ID.search(s)
    if not m:
        return None
    full_id = m[1]
    base_id = re.sub(r"v\d+$", "", full_id, flags=re.IGNORECASE)
    return full_id, base_id


def _github_headers() -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def arxiv_search(query: str, max_results: int = 5) -> dict:
    """Search arXiv for research papers (returns full abstracts, categories, and arXiv IDs).

    Args:
        query: arXiv query. Supports field prefixes like ti: and abs: with AND/OR,
            e.g. 'abs:"flow matching" AND abs:"score matching"', or plain keywords.
        max_results: number of papers to return (1-10).
    """
    try:
        _pace("arxiv_api", ARXIV_API_GAP_S)
        search = arxiv.Search(query=query, max_results=min(max_results, 10), sort_by=arxiv.SortCriterion.Relevance)
        papers = []
        for r in arxiv.Client().results(search):
            parsed = _parse_arxiv_id(r.entry_id)
            papers.append({
                "arxiv_id": parsed[1] if parsed else "",
                "title": r.title,
                "authors": ", ".join(a.name for a in r.authors[:5]),
                "year": r.published.year,
                "updated": r.updated.strftime("%Y-%m-%d") if getattr(r, "updated", None) else "",
                "category": getattr(r, "primary_category", "") or "",
                "url": r.entry_id,
                "abstract": r.summary.strip()[:2500],
            })
        return {"status": "ok", "papers": papers}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def arxiv_read_paper(arxiv_id: str, query: str = "", max_sections: int = 3) -> dict:
    """Read key sections, proofs, or ablation tables inside a specific arXiv paper (HTML with LaTeX, or PDF fallback).

    Args:
        arxiv_id: arXiv identifier returned by arxiv_search or arxiv_citations, e.g. '2210.02747'.
        query: specific theorem, method, equation, or ablation to locate inside the paper (empty = overview sections).
        max_sections: number of paper passages to return (1-5).
    """
    parsed = _parse_arxiv_id(arxiv_id)
    if not parsed:
        return {"status": "error", "message": "Invalid arxiv_id; pass an ID like '2210.02747' from arxiv_search."}
    full_id, base_id = parsed
    try:
        page = urlreader.read(f"https://arxiv.org/abs/{full_id}")
    except Exception as e:
        return {"status": "error", "message": f"Could not read arXiv paper {full_id}: {e}"}

    limit = min(max(int(max_sections), 1), 5)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", page["text"]) if len(b.strip()) >= 80]
    packed: list[str] = []
    buf = ""
    for b in blocks:
        if buf and len(buf) + len(b) + 2 > 2200:
            packed.append(buf)
            buf = b[:2200]
        else:
            buf = f"{buf}\n\n{b}" if buf else b[:2200]
    if buf:
        packed.append(buf)
    if not packed:
        return {"status": "error", "message": f"No readable sections found in arXiv:{full_id}"}

    if (query or "").strip():
        kw = hybrid.KeywordIndex(list(range(len(packed))), packed)
        top_ids = kw.top(query, limit)
        selected = [packed[i] for i in sorted(top_ids)] if top_ids else packed[:limit]
    else:
        selected = packed[:limit]

    return {
        "status": "ok",
        "arxiv_id": base_id,
        "title": page["title"],
        "url": f"https://arxiv.org/abs/{base_id}",
        "sections": [{"index": i + 1, "text": sec[:2400]} for i, sec in enumerate(selected)],
    }


def arxiv_citations(arxiv_id: str, direction: str = "both", max_results: int = 5) -> dict:
    """Traverse a paper's citation graph (foundational references and newer citing papers) via Semantic Scholar.

    Args:
        arxiv_id: arXiv identifier, e.g. '2010.11929'.
        direction: 'citations' (newer follow-ups), 'references' (prerequisites), or 'both'.
        max_results: max papers per direction (1-8).
    """
    parsed = _parse_arxiv_id(arxiv_id)
    if not parsed:
        return {"status": "error", "message": "Invalid arxiv_id; pass an ID like '2010.11929'."}
    _, base_id = parsed
    cap = min(max(int(max_results), 1), 8)
    fields = (
        "title,year,citationCount,influentialCitationCount,"
        "citations.title,citations.year,citations.citationCount,citations.externalIds,"
        "references.title,references.year,references.citationCount,references.externalIds"
    )
    try:
        for attempt in range(2):                 # one retry after a 429 from the shared unauthenticated pool
            if attempt:
                time.sleep(3.0)
            _pace("semantic_scholar", S2_GAP_S)
            r = requests.get(
                f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{base_id}",
                params={"fields": fields},
                timeout=15,
            )
            if getattr(r, "status_code", 200) != 429:
                break
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        return {"status": "error", "message": f"Citation lookup failed: {e}"}

    def _format_neighbors(items: list) -> list[dict]:
        valid = [it for it in (items or []) if isinstance(it, dict) and it.get("title")]
        valid.sort(key=lambda it: int(it.get("citationCount") or 0), reverse=True)
        out = []
        for it in valid:
            ext = it.get("externalIds") or {}
            aid = ext.get("ArXiv") if isinstance(ext, dict) else None
            clean_aid = _parse_arxiv_id(str(aid)) if aid else None
            entry = {
                "title": str(it["title"])[:240],
                "year": it.get("year"),
                "citations": int(it.get("citationCount") or 0),
            }
            # Strict URL allow-listing: ONLY emit a structured "url" when verified on arXiv
            if clean_aid:
                entry["arxiv_id"] = clean_aid[1]
                entry["url"] = f"https://arxiv.org/abs/{clean_aid[1]}"
            out.append(entry)
            if len(out) >= cap:
                break
        return out

    mode = (direction or "both").lower()
    res = {
        "status": "ok",
        "arxiv_id": base_id,
        "title": data.get("title", ""),
        "citation_count": data.get("citationCount", 0),
        "url": f"https://arxiv.org/abs/{base_id}",
    }
    if mode in ("both", "citations"):
        res["cited_by"] = _format_neighbors(data.get("citations") or [])
    if mode in ("both", "references"):
        res["references"] = _format_neighbors(data.get("references") or [])
    return res


def _openalex_abstract(inv_index) -> str:
    """Reconstruct plain abstract text from OpenAlex's `abstract_inverted_index` dict."""
    if not isinstance(inv_index, dict):
        return ""
    pos: dict[int, str] = {}
    for word, slots in inv_index.items():
        if isinstance(slots, list):
            for idx in slots:
                if isinstance(idx, int):
                    pos[idx] = str(word)
    return " ".join(pos[k] for k in sorted(pos))[:2000]


def find_canonical_paper(query: str, max_results: int = 8) -> dict:
    """Find the most-cited arXiv paper matching an ML topic via Semantic Scholar (with OpenAlex CS topics fallback
    when S2's unauthenticated pool returns 429). Includes abstracts and emits only https://arxiv.org/abs/<id> URLs."""
    q = (query or "").strip()
    if not q:
        return {"status": "error", "message": "Empty paper query."}
    cap = min(max(int(max_results), 1), 10)
    headers = {"User-Agent": "residual/1.0"}
    papers: list[dict] = []
    source = ""

    # 1) Try Semantic Scholar paper search (same API & pacing as arxiv_citations)
    with contextlib.suppress(Exception):
        _pace("semantic_scholar", S2_GAP_S)
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": q, "limit": cap, "fields": "title,year,citationCount,externalIds,authors,abstract"},
            headers=headers,
            timeout=12,
        )
        if getattr(r, "status_code", 0) == 200:
            for it in r.json().get("data") or []:
                if not isinstance(it, dict) or not it.get("title"):
                    continue
                ext = it.get("externalIds") or {}
                aid = ext.get("ArXiv") if isinstance(ext, dict) else None
                parsed = _parse_arxiv_id(str(aid)) if aid else None
                if not parsed:
                    continue
                authors = ", ".join(
                    str(a.get("name", "")) for a in (it.get("authors") or [])[:5] if isinstance(a, dict)
                )
                papers.append({
                    "arxiv_id": parsed[1],
                    "title": str(it["title"])[:240],
                    "abstract": str(it.get("abstract") or "")[:2000],
                    "authors": authors,
                    "year": it.get("year"),
                    "citations": int(it.get("citationCount") or 0),
                    "url": f"https://arxiv.org/abs/{parsed[1]}",
                })
            if papers:
                source = "semantic_scholar"

    # 2) Fallback: OpenAlex works API (Computer Science topic field) when S2 returns 429 or no arXiv hits
    if not papers:
        safe_q = re.sub(r"[,:|!()]+", " ", q).strip()
        oa_attempts = [
            {"filter": f"title_and_abstract.search:{safe_q},primary_topic.field.id:fields/17",
             "sort": "cited_by_count:desc", "per-page": cap},
            {"search": q, "filter": "primary_topic.field.id:fields/17", "per-page": cap},
        ]
        try:
            for idx, params in enumerate(oa_attempts):
                _pace("openalex", 0.5)
                r = requests.get("https://api.openalex.org/works", params=params, headers=headers, timeout=12)
                r.raise_for_status()
                for w in r.json().get("results") or []:
                    if not isinstance(w, dict) or not w.get("title"):
                        continue
                    locs = [w.get("primary_location") or {}, *(w.get("locations") or [])]
                    parsed = None
                    for loc in locs:
                        if not isinstance(loc, dict):
                            continue
                        lp = str(loc.get("landing_page_url") or "")
                        if "arxiv.org" in lp.lower() and (p := _parse_arxiv_id(lp)):
                            parsed = p
                            break
                    if not parsed:
                        continue
                    auths = [
                        str((a.get("author") or {}).get("display_name") or "")
                        for a in (w.get("authorships") or [])[:5]
                        if isinstance(a, dict)
                    ]
                    papers.append({
                        "arxiv_id": parsed[1],
                        "title": str(w["title"])[:240],
                        "abstract": _openalex_abstract(w.get("abstract_inverted_index")),
                        "matched_query": idx == 0,  # title_and_abstract.search already confirmed match
                        "authors": ", ".join(a for a in auths if a),
                        "year": w.get("publication_year"),
                        "citations": int(w.get("cited_by_count") or 0),
                        "url": f"https://arxiv.org/abs/{parsed[1]}",
                    })
                if papers:
                    source = "openalex"
                    break
        except Exception as e:
            return {"status": "error", "message": f"Canonical paper lookup failed: {e}"}

    if not papers:
        return {"status": "ok", "source": source or "none", "papers": []}
    papers.sort(key=lambda p: int(p.get("citations") or 0), reverse=True)
    return {"status": "ok", "source": source, "papers": papers}


def warm_search() -> None:
    """Load the search indexes in the background while the planner is still thinking (see runner's on_route)."""
    for store in (vectordb, codeindex):
        if load := getattr(store, "warm", None):          # RAG Engine has nothing to load
            with contextlib.suppress(Exception):          # the search itself reports what is wrong
                load()


def search_local_notes(query: str, top_k: int = 5, file_type: str = "") -> dict:
    """Search the user's own PDFs, Word documents, Markdown notes, power point presentations (semantic + keyword).

    Args:
        query: description of the concept; keep exact jargon and acronyms.
        top_k: number of passages to return (1-10).
        file_type: optional filter, one of 'pdf', 'docx', 'doc', 'md','pptx','ppt'. Empty = everything.
    """
    try:
        if vectordb.count() == 0:
            return {"status": "error",
                    "message": "Notes index is empty. Run: python -m ml_researcher.ingest <folder>"}
        extra = {}
        if VECTOR_BACKEND != "rag_engine":            # multi-query + wider passages: local Chroma index only
            extra = {"alternates": expand.rewrites(query, MULTI_QUERY), "neighbors": NEIGHBOR_HITS}
        return {"status": "ok", "hits": vectordb.search(query, min(top_k, 10), file_type, **extra)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def search_my_code(query: str, top_k: int = 5, language: str = "") -> dict:
    """Search the user's own code (their projects: Python files, notebooks, scripts, configs).
    Each hit is a whole function, class or group of notebook cells, with its file path, symbol and line.

    Args:
        query: what the code does or implements; use names of functions, libraries and ML terms.
        top_k: number of code chunks to return (1-10).
        language: optional file extension filter, e.g. 'py', 'ipynb', 'ts', 'md'. Empty = all code.
    """
    try:
        if codeindex.count() == 0:
            return {"status": "error",
                    "message": "Code index is empty. Run: python -m ml_researcher.ingest --code"}
        return {"status": "ok", "hits": codeindex.search(query, min(top_k, 10), language)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def find_in_my_code(text: str, whole_word: bool = True, max_results: int = 30) -> dict:
    """Find every line that contains an exact name or text in the user's own code. Use it for where a name is defined,
    called or used; use search_my_code to search by meaning. Files are read as they are now, but one that was created,
    renamed or moved in the last 10 minutes can be missing (in the last minute, if there are no matches at all).

    Args:
        text: the exact text, matched literally and case-sensitively, e.g. 'apply_rope' or 'optimizer.step('.
        whole_word: True matches 'fit' but not 'fitted'; False also matches inside longer names.
        max_results: most matching lines to return (1-30); total_matches always counts all of them.
    """
    try:
        return {"status": "ok", **codeindex.find_text(text, whole_word, max_results)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def github_search(query: str, max_results: int = 5) -> dict:
    """Search GitHub repositories for implementations of an ML idea.

    Args:
        query: GitHub search syntax, e.g. 'flow matching language:python stars:>20'.
        max_results: number of repositories to return (1-10).
    """
    try:
        r = requests.get("https://api.github.com/search/repositories",
                         params={"q": query, "per_page": min(max_results, 10)},
                         headers=_github_headers(), timeout=20)
        r.raise_for_status()
        repos = [{"name": it["full_name"], "url": it["html_url"],
                  "stars": it["stargazers_count"],
                  "description": (it["description"] or "")[:500],
                  "language": it["language"], "updated": it["pushed_at"][:10],
                  "topics": (it.get("topics") or [])[:6]}
                 for it in r.json().get("items", [])
                 if isinstance(it.get("html_url"), str) and it["html_url"].startswith("https://github.com/")]
        return {"status": "ok", "repos": repos}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def github_code_search(query: str, repo: str = "", max_results: int = 5) -> dict:
    """Search for specific Python/code files inside a matched GitHub repository (or across GitHub).

    Args:
        query: code or filename terms, e.g. 'CausalSelfAttention language:python' or 'PatchEmbed'.
        repo: optional 'owner/name' repository from github_search, e.g. 'karpathy/nanoGPT'.
        max_results: number of matching files to return (1-8).
    """
    clean_repo = (repo or "").strip().strip("/")
    if clean_repo and not _REPO_NAME.match(clean_repo):
        return {"status": "error", "message": "Invalid repo format; expected 'owner/name'."}
    q = f"{query} repo:{clean_repo}".strip() if clean_repo else query
    try:
        r = requests.get("https://api.github.com/search/code",
                         params={"q": q, "per_page": min(max(int(max_results), 1), 8)},
                         headers=_github_headers(), timeout=20)
        r.raise_for_status()
        files = []
        for it in r.json().get("items", []):
            path = str(it.get("path") or "")
            full_repo = str((it.get("repository") or {}).get("full_name") or "")
            html_url = str(it.get("html_url") or "")
            if not path or codeindex.is_secret_file(Path(path)):
                continue
            if not html_url.startswith("https://github.com/"):
                continue
            files.append({"repo": full_repo, "path": path, "url": html_url})
        return {"status": "ok", "files": files}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def github_list_files(repo: str, path: str = "") -> dict:
    """List non-secret files at the top level (or a subdirectory) of a GitHub repo via the contents API."""
    clean_repo = (repo or "").strip().strip("/")
    if not _REPO_NAME.match(clean_repo):
        return {"status": "error", "message": "Invalid repo; expected 'owner/name'."}
    clean_path = (path or "").strip().strip("/")
    if clean_path and (
        ".." in clean_path.split("/")
        or "\\" in clean_path
        or "://" in clean_path
        or any(ch in clean_path for ch in "?#%")
        or any(ord(ch) < 32 for ch in clean_path)
    ):
        return {"status": "error", "message": f"Refused unsafe directory path '{path}'."}
    endpoint = (
        f"https://api.github.com/repos/{clean_repo}/contents/{quote(clean_path, safe='/')}"
        if clean_path else f"https://api.github.com/repos/{clean_repo}/contents"
    )
    try:
        r = requests.get(endpoint, headers=_github_headers(), timeout=20)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        return {"status": "error", "message": f"Could not list files in {clean_repo}: {e}"}
    if not isinstance(payload, list):
        return {"status": "ok", "files": [], "dirs": []}
    files, dirs = [], []
    for it in payload:
        if not isinstance(it, dict):
            continue
        itype = it.get("type")
        if itype not in ("file", "dir"):
            continue
        fpath = str(it.get("path") or "")
        html_url = str(it.get("html_url") or "")
        if not fpath or codeindex.is_secret_file(Path(fpath)):
            continue
        if not html_url.startswith("https://github.com/"):
            continue
        entry = {"repo": clean_repo, "path": fpath, "url": html_url}
        if itype == "file":
            files.append(entry)
        else:
            dirs.append(entry)
    return {"status": "ok", "files": files, "dirs": dirs}


def github_read_file(repo: str, path: str = "README.md") -> dict:
    """Read README.md or a specific source file from a GitHub repository returned by github_search.

    Args:
        repo: 'owner/name' of an allowed repository from github_search, e.g. 'karpathy/nanoGPT'.
        path: relative file path inside the repo, e.g. 'README.md' or 'model.py'.
    """
    clean_repo = (repo or "").strip().strip("/")
    if not _REPO_NAME.match(clean_repo):
        return {"status": "error", "message": "Invalid repo; expected 'owner/name' from github_search."}
    clean_path = (path or "README.md").strip().lstrip("/")
    if (
        not clean_path
        or ".." in clean_path.split("/")
        or "\\" in clean_path
        or "://" in clean_path
        or any(ch in clean_path for ch in "?#%")         # no query/fragment injection (e.g. ?ref=attacker-branch)
        or any(ord(ch) < 32 for ch in clean_path)
        or codeindex.is_secret_file(Path(clean_path))
    ):
        return {"status": "error", "message": f"Refused unsafe or secret file path '{path}'."}

    is_readme = clean_path.lower() == "readme.md"
    endpoint = (f"https://api.github.com/repos/{clean_repo}/readme" if is_readme
                else f"https://api.github.com/repos/{clean_repo}/contents/{quote(clean_path, safe='/')}")
    try:
        r = requests.get(endpoint, headers=_github_headers(), timeout=20)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        return {"status": "error", "message": f"Could not read {clean_repo}/{clean_path}: {e}"}

    if isinstance(payload, list):
        entries = [str(it.get("path") or it.get("name")) for it in payload[:30] if isinstance(it, dict)]
        return {
            "status": "ok",
            "repo": clean_repo,
            "path": clean_path,
            "url": f"https://github.com/{clean_repo}/tree/HEAD/{clean_path}",
            "directory_entries": entries,
        }
    if not isinstance(payload, dict) or payload.get("type") not in ("file", None):
        return {"status": "error", "message": f"Unsupported GitHub content object at {clean_path}"}
    size = int(payload.get("size") or 0)
    if size > 250_000:
        return {"status": "error", "message": f"File too large ({size:,} bytes; max 250,000 bytes)"}
    raw_b64 = payload.get("content") or ""
    try:
        decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace") if raw_b64 else ""
    except Exception as e:
        return {"status": "error", "message": f"Could not decode {clean_path}: {e}"}
    redacted, _ = codeindex.redact(decoded)
    html_url = str(payload.get("html_url") or "")
    prefix = f"https://github.com/{clean_repo}"
    safe_url = html_url if html_url.lower().startswith(prefix.lower()) else prefix
    return {
        "status": "ok",
        "repo": clean_repo,
        "path": str(payload.get("path") or clean_path),
        "url": safe_url,
        "truncated": len(redacted) > 6000,
        "content": redacted[:6000],
    }


def _youtube_error(e: Exception) -> str:
    """Why a YouTube search failed, without the API key: Google's error text quotes the request URL."""
    status = getattr(getattr(e, "resp", None), "status", None)
    text = f"HTTP {status}: {getattr(e, 'reason', '')}" if status else f"{type(e).__name__}: {e}"
    if YOUTUBE_API_KEY:
        text = text.replace(YOUTUBE_API_KEY, "<redacted>")
    return "YouTube search failed: " + re.sub(r"(?i)(\bkey=)[^&\s\"'>]+", r"\1<redacted>", text)[:300]


def youtube_search(query: str, max_results: int = 5) -> dict:
    """Search YouTube for explanatory videos: lectures, tutorials, paper walkthroughs.

    Args:
        query: search keywords, e.g. 'flow matching explained lecture'.
        max_results: number of videos to return (1-10).
    """
    try:
        from googleapiclient.discovery import build
        yt = build("youtube", "v3", developerKey=YOUTUBE_API_KEY, cache_discovery=False)
        res = yt.search().list(q=query, part="snippet", type="video",
                               maxResults=min(max_results, 10),
                               relevanceLanguage="en").execute()
        videos = []
        for it in res.get("items", []):
            vid = str((it.get("id") or {}).get("videoId") or "")
            if not _YT_ID.match(vid):
                continue
            videos.append({
                "video_id": vid,
                "title": html.unescape(it["snippet"]["title"]),
                "channel": it["snippet"]["channelTitle"],
                "url": f"https://www.youtube.com/watch?v={vid}",
                "published": it["snippet"]["publishedAt"][:10],
                "description": html.unescape(it["snippet"]["description"])[:500],
            })
        return {"status": "ok", "videos": videos}
    except Exception as e:
        return {"status": "error", "message": _youtube_error(e)}


def _is_youtube_https(url: str) -> bool:
    parts = urlparse(url or "")
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (host == "youtube.com" or host.endswith(".youtube.com"))


def _extract_caption_track_url(watch_html: str) -> str | None:
    marker = '"captionTracks":'
    idx = watch_html.find(marker)
    if idx == -1:
        return None
    arr_start = watch_html.find("[", idx + len(marker))
    if arr_start == -1:
        return None
    depth, end = 0, -1
    in_str, esc = False, False
    for pos in range(arr_start, min(len(watch_html), arr_start + 50_000)):
        ch = watch_html[pos]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break
    if end == -1:
        return None
    try:
        tracks = json.loads(watch_html[arr_start:end])
    except json.JSONDecodeError:
        return None
    if not isinstance(tracks, list) or not tracks:
        return None
    chosen = next(
        (t for t in tracks if isinstance(t, dict) and str(t.get("languageCode", "")).lower().startswith("en")),
        tracks[0] if isinstance(tracks[0], dict) else None,
    )
    base_url = str((chosen or {}).get("baseUrl") or "")
    return base_url if _is_youtube_https(base_url) else None


def _parse_timedtext_xml(xml_bytes: bytes) -> list[tuple[int, str]]:
    if not (xml_bytes or b"").strip():
        return []
    parser = lxml.etree.XMLParser(resolve_entities=False, no_network=True, recover=True)
    try:
        root = lxml.etree.fromstring(xml_bytes, parser=parser)
    except lxml.etree.XMLSyntaxError:
        return []
    if root is None:
        return []
    cues: list[tuple[int, str]] = []
    for el in root.xpath(".//text | .//p"):
        raw_t = el.get("start")
        if raw_t is not None:
            try:
                sec = int(float(raw_t))
            except ValueError:
                continue
        elif el.get("t") is not None:
            try:
                sec = int(float(el.get("t")) / 1000.0)
            except ValueError:
                continue
        else:
            continue
        txt = html.unescape(" ".join("".join(el.itertext()).split())).strip()
        if txt:
            cues.append((max(0, sec), txt))
    return cues


def _cues_from_snippets(snippets) -> list[tuple[int, str]]:
    cues: list[tuple[int, str]] = []
    for item in snippets or ():
        start = item.get("start") if isinstance(item, dict) else getattr(item, "start", None)
        raw_text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
        if start is None or raw_text is None:
            continue
        try:
            sec = max(0, int(float(start)))
        except (TypeError, ValueError):
            continue
        txt = html.unescape(" ".join(str(raw_text).split())).strip()
        if txt:
            cues.append((sec, txt))
    return cues


def _fetch_transcript_via_api(vid: str) -> list[tuple[int, str]]:
    api = _YouTubeTranscriptApi()
    try:
        snippets = api.fetch(vid, languages=("en", "en-US", "en-GB"))
    except Exception as e:
        if type(e).__name__ != "NoTranscriptFound" or not hasattr(api, "list"):
            raise
        first = next(iter(api.list(vid)), None)
        if first is None:
            raise
        if getattr(first, "is_translatable", False) and hasattr(first, "translate"):
            first = first.translate("en")
        snippets = first.fetch()
    return _cues_from_snippets(snippets)


def _fetch_transcript_via_scraper(vid: str) -> tuple[list[tuple[int, str]], str | None]:
    _, watch_bytes, _ = urlreader._download(f"https://www.youtube.com/watch?v={vid}")
    track_url = _extract_caption_track_url(watch_bytes.decode("utf-8", errors="ignore"))
    if not track_url or not _is_youtube_https(track_url):
        return [], "No public English captions available for this video."
    _, xml_bytes, _ = urlreader._download(track_url, extra_types=urlreader.XML_TYPES)   # served as text/xml
    return _parse_timedtext_xml(xml_bytes), None


def _transcript_error_message(exc: Exception) -> str:
    name = type(exc).__name__
    raw = str(exc) or ""
    low = raw.lower()
    if name == "TranscriptsDisabled":
        return "Captions are disabled for this video."
    if name == "NoTranscriptFound":
        return "No public captions are available for this video."
    if name == "VideoUnavailable":
        return "This YouTube video is unavailable."
    if name in ("RequestBlocked", "IpBlocked"):
        return "YouTube temporarily blocked caption requests from this network."
    if "document is empty" in low or "no element found" in low or name in ("XMLSyntaxError", "ParseError"):
        return "YouTube returned an empty caption track (captions may be unavailable or blocked for this video)."
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), name)
    return f"Transcript unavailable: {first_line[:200]}"


def youtube_transcript(video_id: str, query: str = "", max_segments: int = 5) -> dict:
    """Fetch timestamped lecture transcript excerpts for a YouTube video returned by youtube_search.

    Args:
        video_id: 11-character YouTube video ID from youtube_search (e.g. 'kCc8FmEb1nY').
        query: optional technical terms or derivation topic to jump to the matching timestamps.
        max_segments: number of ~45-second timestamped segments to return (1-8).
    """
    raw = (video_id or "").strip()
    vid = raw if _YT_ID.match(raw) else ((m := _YT_URL_ID.search(raw)) and m[1])
    if not vid:
        return {"status": "error", "message": "Invalid video_id; pass an 11-char ID from youtube_search."}

    try:
        _pace("youtube", YOUTUBE_GAP_S)
        if _YouTubeTranscriptApi is not None:
            cues = _fetch_transcript_via_api(vid)
        else:
            cues, err_msg = _fetch_transcript_via_scraper(vid)
            if err_msg:
                return {"status": "error", "message": err_msg}
    except Exception as e:
        return {"status": "error", "message": _transcript_error_message(e)}

    if not cues:
        return {
            "status": "error",
            "message": (
                "YouTube returned an empty caption track "
                "(captions may be unavailable or blocked for this video)."
            ),
        }

    windows: list[dict] = []
    win_start, buf = cues[0][0], []
    for sec, txt in cues:
        if buf and (sec - win_start >= 45 or sum(len(x) for x in buf) > 650):
            mm, ss = divmod(win_start, 60)
            hh, mm = divmod(mm, 60)
            stamp = f"{hh}:{mm:02d}:{ss:02d}" if hh else f"{mm}:{ss:02d}"
            windows.append({
                "timestamp": stamp,
                "seconds": win_start,
                "url": f"https://www.youtube.com/watch?v={vid}&t={win_start}s",
                "text": " ".join(buf)[:800],
            })
            win_start, buf = sec, []
        buf.append(txt)
    if buf:
        mm, ss = divmod(win_start, 60)
        hh, mm = divmod(mm, 60)
        stamp = f"{hh}:{mm:02d}:{ss:02d}" if hh else f"{mm}:{ss:02d}"
        windows.append({
            "timestamp": stamp,
            "seconds": win_start,
            "url": f"https://www.youtube.com/watch?v={vid}&t={win_start}s",
            "text": " ".join(buf)[:800],
        })

    cap = min(max(int(max_segments), 1), 8)
    if (query or "").strip() and len(windows) > cap:
        kw = hybrid.KeywordIndex(list(range(len(windows))), [w["text"] for w in windows])
        hits = kw.top(query, cap)
        chosen = [windows[i] for i in sorted(hits)] if hits else windows[:cap]
    elif len(windows) > cap:
        step = max(1, len(windows) // cap)
        chosen = [windows[i] for i in range(0, len(windows), step)][:cap]
    else:
        chosen = windows

    return {
        "status": "ok",
        "video_id": vid,
        "url": f"https://www.youtube.com/watch?v={vid}",
        "segments": chosen,
    }
