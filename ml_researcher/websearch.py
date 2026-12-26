"""Optional web search for brand-new papers, behind strict guardrails.

Runs only when the user's message contains /web (and WEB_SEARCH is on). Uses Gemini's built-in Google
Search grounding, but treats it purely as a source finder:
  1. Gemini's own grounded answer text is thrown away; only its list of sources is used.
  2. Each source is a Google redirect link; its real target is read from the redirect WITHOUT following it,
     and must be https with a non-root path on an allow-listed academic/ML domain.
  3. arXiv papers are re-fetched from the official arXiv API: title, authors, date and abstract come from
     arXiv, not from the web page.
  4. Top allow-listed academic venue pages (OpenReview, NeurIPS, PMLR, ACL, CVF, JMLR, HuggingFace papers)
     are read via urlreader's DNS-pinned HTTPS fetcher (re-verifying the final post-redirect host remains
     on the allow-list); URLs inside their text are never added to allowed_urls.
"""
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

import requests
from langchain_core.messages import HumanMessage, SystemMessage

from . import urlreader
from .config import MAIN_MODEL, WEB_SEARCH
from .guards import suspicious
from .lazy import lazy
from .prompts import prompt

arxiv = lazy("arxiv")

log = logging.getLogger("ml_researcher.websearch")
WEB_MAX_SOURCES = 8
MAX_VENUE_READS = 3
ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?")
REDIRECT_DOMAINS = {"vertexaisearch.cloud.google.com", "google.com"}
VENUE_READ_DOMAINS = {"openreview.net", "proceedings.neurips.cc", "proceedings.mlr.press",
                      "aclanthology.org", "openaccess.thecvf.com", "jmlr.org", "huggingface.co"}
LINK_ONLY_DOMAINS = VENUE_READ_DOMAINS | {"github.com"}
SEARCH_PROMPT = prompt("WEB_SEARCH")
_llm = None


def available() -> bool:
    """Grounded search is a Gemini feature: on only for a google_genai MAIN_MODEL and WEB_SEARCH=true."""
    return WEB_SEARCH and MAIN_MODEL.startswith("google_genai:")


def _grounded_llm():
    global _llm
    if _llm is None:
        from .llm import chat_model
        _llm = chat_model(MAIN_MODEL, effort="low").bind_tools([{"google_search": {}}])
    return _llm


def _has_nonroot_path(url: str) -> bool:
    """Bare root domains (e.g. https://huggingface.co/) are rejected so they never enter allowed_urls."""
    parts = urlparse(url or "")
    return bool(parts.path.strip("/") or parts.query)


def _resolve(redirect: str) -> str | None:
    """Real target of a grounding redirect, read from its Location header (the target is never fetched here)."""
    if _allowed(redirect, {"arxiv.org"} | LINK_ONLY_DOMAINS):
        return redirect if _has_nonroot_path(redirect) else None
    if not _allowed(redirect, REDIRECT_DOMAINS):
        return None
    try:
        with requests.get(redirect, allow_redirects=False, stream=True, timeout=10) as r:
            loc = r.headers.get("Location") if r.status_code in (301, 302, 303, 307, 308) else None
            return loc if (loc and _has_nonroot_path(loc)) else None
    except (requests.RequestException, ValueError):
        return None


_PLAIN_HOST = re.compile(r"[a-z0-9.-]+")


def _host(url: str) -> str:
    """The site of a link, or "" unless it is a plain host name: a backslash or user@ in it makes a browser open
    another site than the one urlparse sees."""
    try:
        host = urlparse(url).netloc.lower()
    except ValueError:
        return ""
    return host.removeprefix("www.") if _PLAIN_HOST.fullmatch(host) else ""


def _allowed(url: str, domains: set) -> bool:
    host = _host(url)
    return bool(host) and urlparse(url).scheme == "https" and any(host == d or host.endswith("." + d) for d in domains)


def _openreview_note(url: str) -> dict | None:
    """Fetch structured OpenReview paper metadata via DNS-pinned HTTPS when url is openreview.net/forum?id=..."""
    parts = urlparse(url)
    if _host(url) != "openreview.net":
        return None
    note_id = (parse_qs(parts.query).get("id") or [""])[0].strip()
    if not re.match(r"^[A-Za-z0-9_-]{4,40}$", note_id):
        return None
    api_url = f"https://api2.openreview.net/notes?id={note_id}"
    try:
        r = urlreader._get(api_url, urlreader._check_host(api_url))
        try:
            if r.status != 200:
                return None
            raw = r.read(250_000)
        finally:
            urlreader._close(r)            # release the connection and close its pool
        notes = (json.loads(raw.decode("utf-8", errors="ignore")).get("notes") or [])
        if not notes or not isinstance(notes[0], dict):
            return None
        content = notes[0].get("content") or {}

        def _val(field):
            v = content.get(field)
            if isinstance(v, dict):
                v = v.get("value")
            if isinstance(v, list):
                return ", ".join(str(x) for x in v[:5])
            return str(v or "").strip()

        title, abstract = _val("title"), _val("abstract")
        if not title and not abstract:
            return None
        authors = _val("authors")
        venue = _val("venue")
        canonical = f"https://openreview.net/forum?id={note_id}"
        header = f"{title}" + (f" ({authors})" if authors else "") + (f" [{venue}]" if venue else "")
        return {"url": canonical, "summary": f"- {header} {canonical}\n  Abstract: {abstract[:1500]}"}
    except Exception:
        return None


_REDIRECT_REJECTED = "__redirect_rejected__"


def _read_venue(url: str) -> tuple[str, str] | str | None:
    """Safely read an allow-listed ML venue page via urlreader (DNS-pinned HTTPS + per-hop allowed_hosts check).
    Returns (verified_final_url, formatted_entry), _REDIRECT_REJECTED if an off-allowlist redirect occurred,
    or None on transient read errors."""
    if not _allowed(url, VENUE_READ_DOMAINS) or not _has_nonroot_path(url):
        return None
    if _host(url) == "huggingface.co" and not urlparse(url).path.startswith("/papers/"):
        return None
    if note := _openreview_note(url):
        if suspicious(note["summary"]):
            log.warning("suspicious text in OpenReview note %s", note["url"])
        return note["url"], note["summary"]
    try:
        if urlreader._accepts_kw(urlreader.read, "allowed_hosts"):
            page = urlreader.read(url, allowed_hosts=VENUE_READ_DOMAINS)
        else:
            page = urlreader.read(url)
    except urlreader.ReadError as e:
        if "not in allowed hosts" in str(e).lower():
            log.warning("dropped web venue redirect leaving allow-list: %s (%s)", url, e)
            return _REDIRECT_REJECTED
        return None
    except Exception:
        return None
    final_url = page["url"]
    # Post-redirect defense: final URL must STILL be on VENUE_READ_DOMAINS with a non-root path & HF /papers/ rule
    if (
        not _allowed(final_url, VENUE_READ_DOMAINS)
        or not _has_nonroot_path(final_url)
        or (_host(final_url) == "huggingface.co" and not urlparse(final_url).path.startswith("/papers/"))
    ):
        log.warning("dropped web venue redirect leaving allow-list: %s -> %s", url, final_url)
        return _REDIRECT_REJECTED
    excerpt = re.sub(r"\s+", " ", page["text"]).strip()[:1200]
    if suspicious(excerpt):
        log.warning("suspicious phrases in web venue %s", final_url)
    title = page["title"] or _host(final_url)
    return final_url, f"- {title} — {final_url}\n  Verified venue excerpt: {excerpt}"


def search(topic: str) -> tuple[str, list, dict]:
    """(findings text, verified URLs, stats). Only verified allow-listed URLs are returned."""
    reply = _grounded_llm().invoke([SystemMessage(SEARCH_PROMPT), HumanMessage(f"Topic: {topic}")])
    meta = reply.response_metadata.get("grounding_metadata") or {}
    chunks = [c["web"] for c in meta.get("grounding_chunks") or [] if c.get("web")]
    arxiv_ids, links, dropped = [], [], []
    candidates = chunks[: WEB_MAX_SOURCES * 2]
    with ThreadPoolExecutor(4) as ex:        # plain redirect lookups (not model calls), independent of each other
        targets = list(ex.map(lambda w: _resolve(w.get("uri", "")), candidates))
    for web, target in zip(candidates, targets, strict=True):
        if not target:
            dropped.append(web.get("domain") or "unresolved")
        elif (m := ARXIV_ID.search(target)) and _allowed(target, {"arxiv.org"}):
            if m[1] not in arxiv_ids:
                arxiv_ids.append(m[1])
        elif _allowed(target, LINK_ONLY_DOMAINS) and _has_nonroot_path(target):
            if target not in links:
                links.append(target)
        else:
            dropped.append(_host(target) or "invalid")

    papers = []
    if arxiv_ids:                                   # the paper's details come from arXiv itself
        try:
            papers = list(arxiv.Client().results(arxiv.Search(id_list=arxiv_ids[:WEB_MAX_SOURCES])))
        except Exception as e:
            log.warning("arXiv verification failed: %s", e)
    links = links[: max(0, WEB_MAX_SOURCES - len(papers))]

    parts = [f"- {p.title} ({', '.join(a.name for a in p.authors[:5])}, {p.published:%Y-%m-%d}) {p.entry_id}\n"
             f"  Abstract: {p.summary.strip()[:2000]}" for p in papers]
    verified_urls = [p.entry_id for p in papers]

    to_read = [u for u in links if _allowed(u, VENUE_READ_DOMAINS)][:MAX_VENUE_READS]
    read_map: dict[str, tuple[str, str]] = {}
    rejected_redirects: set[str] = set()
    if to_read:
        with ThreadPoolExecutor(min(3, len(to_read))) as ex:
            for orig, res in zip(to_read, ex.map(_read_venue, to_read), strict=True):
                if res == _REDIRECT_REJECTED:
                    rejected_redirects.add(orig)
                    dropped.append(_host(orig) or "redirect_rejected")
                elif res is not None:
                    read_map[orig] = res

    venue_verified = 0
    for u in links:
        if u in rejected_redirects:
            continue
        if u in read_map:
            final_u, formatted = read_map[u]
            parts.append(formatted)
            if final_u not in verified_urls:
                verified_urls.append(final_u)
            venue_verified += 1
        else:
            parts.append(f"- link only (content not verified): {u}")
            if u not in verified_urls:
                verified_urls.append(u)

    stats = {"queries": meta.get("web_search_queries") or [], "sources": len(chunks),
             "arxiv_verified": len(papers), "venue_verified": venue_verified,
             "links": len(links), "dropped": dropped}
    log.info("web search: %d arXiv verified, %d venue read, %d links, %d dropped",
             len(papers), venue_verified, len(links), len(dropped),
             extra={"json_fields": {"event": "web_search", "topic": topic[:200], **stats}})
    text = "\n".join(parts) if parts else "(no results: no verified sources found)"
    return text, verified_urls, stats
