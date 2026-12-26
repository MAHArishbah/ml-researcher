"""Fixed sources and safe fetchers for the Nightly Digest.

Sources (hard-coded, never editable from the UI or by any model):
  1. arXiv API (via the official `arxiv` library): cs.LG, cs.CL, cs.CV, cs.AI, stat.ML from the last 36 h,
     sorted by submittedDate, at most 1,000 results in pages of 100, paced at ARXIV_API_GAP_S.
  2. Hugging Face Daily Papers (https://huggingface.co/api/daily_papers): read ONLY validated arXiv IDs and
     upvote counts, then fetch paper metadata from the arXiv API in ONE `id_list` request.
  3. Verified lab and ML blog RSS/Atom feeds (FEEDS): fetched sequentially at 1 req/s via urlreader's DNS-pinned
     HTTPS downloader with per-hop host pinning, strict content-type filtering, size/time caps, and defusedxml.

Links found inside feed items are validated against each feed's `allowed_link_hosts` (https, no dot segments) and
are NEVER fetched by anything.
"""
from __future__ import annotations

import email.utils
import hashlib
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import arxiv
import defusedxml.ElementTree as DefusedET
import lxml.etree
import lxml.html

from . import guards, tools, urlreader

log = logging.getLogger("ml_researcher.digest_sources")

USER_AGENT = "residual/1.0 (personal reading digest)"
DIGEST_HEADERS = {"User-Agent": USER_AGENT}

ARXIV_CATEGORIES = ("cs.LG", "cs.CL", "cs.CV", "cs.AI", "stat.ML")
ARXIV_WINDOW_HOURS = 36
ARXIV_MAX_RESULTS = 1000
ARXIV_PAGE_SIZE = 100

HF_DAILY_PAPERS_URL = "https://huggingface.co/api/daily_papers"
HF_ALLOWED_HOSTS = frozenset({"huggingface.co"})
HF_MAX_BYTES = 1_000_000            # 1 MB hard cap for HF JSON

FEED_MAX_BYTES = 2_000_000          # 2 MB hard cap per RSS/Atom feed
FEED_MAX_ENTRIES = 50               # max entries read per feed
FEED_GAP_S = 1.0                    # 1 feed request per second, sequential (no threads)

TITLE_MAX_CHARS = 300
SUMMARY_MAX_CHARS = 1500
AUTHOR_MAX_CHARS = 200


@dataclass(frozen=True)
class FeedSpec:
    name: str
    feed_url: str
    allowed_link_hosts: tuple[str, ...]


# Verified by hand over HTTPS (HTTP 200, RSS/Atom XML, no cross-host redirects, < 2 MB).
# Changing this list requires editing code; it is never editable from the UI or by the model.
FEEDS: tuple[FeedSpec, ...] = (
    FeedSpec("Google DeepMind", "https://deepmind.google/blog/rss.xml", ("deepmind.google",)),
    FeedSpec("Google Research", "https://research.google/blog/rss/", ("research.google",)),
    FeedSpec("OpenAI News", "https://openai.com/news/rss.xml", ("openai.com",)),
    FeedSpec("Hugging Face Blog", "https://huggingface.co/blog/feed.xml", ("huggingface.co",)),
    FeedSpec("PyTorch Blog", "https://pytorch.org/blog/feed/", ("pytorch.org",)),
    FeedSpec("BAIR Blog", "https://bair.berkeley.edu/blog/feed.xml", ("bair.berkeley.edu",)),
    FeedSpec("Lilian Weng", "https://lilianweng.github.io/index.xml", ("lilianweng.github.io",)),
    FeedSpec(
        "Sebastian Raschka (Ahead of AI)",
        "https://sebastianraschka.com/rss_feed.xml",
        ("sebastianraschka.com", "magazine.sebastianraschka.com"),
    ),
    FeedSpec("Andrej Karpathy", "https://karpathy.bearblog.dev/feed/", ("karpathy.bearblog.dev",)),
    FeedSpec("The Gradient", "https://thegradient.pub/rss/", ("thegradient.pub",)),
)

FEEDS_BY_NAME: dict[str, FeedSpec] = {f.name: f for f in FEEDS}
ALL_ALLOWED_LINK_HOSTS: frozenset[str] = frozenset(
    {"arxiv.org"} | {h for f in FEEDS for h in f.allowed_link_hosts}
)

# Control chars (C0/DEL/C1) and zero-width / bidi spoofing code points
_CTRL_AND_ZW = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]"
)
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}"
_DC_NS = "{http://purl.org/dc/elements/1.1/}"


def clean_text(raw: str, max_len: int) -> str:
    """Strip HTML (dropping scripts/styles/iframes/etc. like urlreader._html_text), remove control and
    zero-width characters, normalize whitespace, and cap length."""
    s = _CTRL_AND_ZW.sub("", str(raw or ""))
    if not s.strip():
        return ""
    if "<" in s and ">" in s:
        try:
            doc = lxml.html.fragment_fromstring(s, create_parent="div")
            for el in doc.xpath(urlreader.DROP):
                el.drop_tree()
            s = doc.text_content()
        except (lxml.etree.ParserError, ValueError):
            pass
    s = _CTRL_AND_ZW.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:max_len]


_UNSAFE_LINK_CHARS = frozenset("()<>[]\"'\\")


def is_safe_item_link(url: str, allowed_hosts: Iterable[str]) -> bool:
    """True only if `url` is https, <= 2048 chars, has no whitespace/control/zero-width/BiDi or Markdown-breakout
    chars, no dot segments, and its host is in `allowed_hosts` (exact host or subdomain match)."""
    u = (url or "").strip()
    if not u or len(u) > 2048:
        return False
    if _CTRL_AND_ZW.search(u):
        return False
    if any(ch.isspace() or ord(ch) < 32 or (127 <= ord(ch) <= 159) or ch in _UNSAFE_LINK_CHARS for ch in u):
        return False
    if not urlreader._host_allowed(u, allowed_hosts):
        return False
    return not guards._has_dot_segments(u)


def allowed_hosts_for_item(source: str, kind: str) -> frozenset[str]:
    """Allowed link hosts for a stored digest item, used to re-validate URLs at render time."""
    if kind == "paper":
        return frozenset({"arxiv.org"})
    spec = FEEDS_BY_NAME.get(source or "")
    if spec is not None:
        return frozenset(spec.allowed_link_hosts)
    return frozenset()


def item_dedup_id(kind: str, arxiv_id: str, url: str, source: str, guid: str = "", title: str = "") -> str:
    """Stable dedup key: base arXiv ID for papers; otherwise sha1 of norm_url(url) or of feed GUID."""
    if kind == "paper" and arxiv_id:
        parsed = tools._parse_arxiv_id(arxiv_id)
        if parsed:
            return parsed[1]
    if url:
        return hashlib.sha1(guards.norm_url(url).encode("utf-8")).hexdigest()
    seed = f"{source}::{(guid or title or '').strip()}"
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()


def _parse_date(raw: str) -> str:
    """Parse RFC 2822 or ISO-8601 feed timestamps to UTC ISO-8601 (YYYY-MM-DDTHH:MM:SSZ), else ''."""
    s = (raw or "").strip()
    if not s:
        return ""
    try:
        dt = email.utils.parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        pass
    try:
        iso = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return ""


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def _first_text(el, *names: str) -> str:
    for name in names:
        child = el.find(name)
        if child is not None and (child.text or "").strip():
            return child.text
    return ""


def _extract_entry_link(el, is_atom: bool) -> str:
    if is_atom:
        links = el.findall(f"{_ATOM_NS}link") or el.findall("link")
        for lk in links:
            rel = (lk.get("rel") or "alternate").strip().lower()
            href = (lk.get("href") or "").strip()
            if rel == "alternate" and href:
                return href
        for lk in links:
            href = (lk.get("href") or "").strip()
            if href:
                return href
        return ""
    lk = el.find("link")
    if lk is not None:
        if (lk.text or "").strip():
            return lk.text.strip()
        if (lk.get("href") or "").strip():
            return lk.get("href").strip()
    return ""


def parse_feed_xml(xml_bytes: bytes, feed: FeedSpec) -> list[dict]:
    """Parse RSS or Atom XML strictly with defusedxml (DTDs, entities, and external references forbidden)."""
    root = DefusedET.fromstring(
        xml_bytes,
        forbid_dtd=True,
        forbid_entities=True,
        forbid_external=True,
    )
    root_tag = _local_tag(root.tag)
    is_atom = root_tag == "feed"
    if is_atom:
        entries = root.findall(f"{_ATOM_NS}entry") or root.findall("entry")
    else:
        entries = root.findall(".//item") or root.findall(f".//{_ATOM_NS}entry")
        if entries and _local_tag(entries[0].tag) == "entry":
            is_atom = True

    items: list[dict] = []
    for entry in entries[:FEED_MAX_ENTRIES]:
        if is_atom:
            raw_title = _first_text(entry, f"{_ATOM_NS}title", "title")
            raw_summary = _first_text(entry, f"{_ATOM_NS}summary", "summary", f"{_ATOM_NS}content", "content")
            author_el = entry.find(f"{_ATOM_NS}author") or entry.find("author")
            raw_author = _first_text(author_el, f"{_ATOM_NS}name", "name") if author_el is not None else ""
            raw_date = _first_text(entry, f"{_ATOM_NS}published", "published", f"{_ATOM_NS}updated", "updated")
            raw_guid = _first_text(entry, f"{_ATOM_NS}id", "id")
        else:
            raw_title = _first_text(entry, "title")
            raw_summary = _first_text(entry, "description", f"{_CONTENT_NS}encoded", "summary")
            raw_author = _first_text(entry, f"{_DC_NS}creator", "author")
            raw_date = _first_text(entry, "pubDate", f"{_DC_NS}date", "published", "updated")
            raw_guid = _first_text(entry, "guid", "id")

        title = clean_text(raw_title, TITLE_MAX_CHARS)
        summary = clean_text(raw_summary, SUMMARY_MAX_CHARS)
        if not title:
            continue
        raw_link = _extract_entry_link(entry, is_atom)
        safe_url = raw_link if is_safe_item_link(raw_link, feed.allowed_link_hosts) else ""
        guid = clean_text(raw_guid, 300)
        authors = clean_text(raw_author, AUTHOR_MAX_CHARS)
        published = _parse_date(raw_date)
        iid = item_dedup_id("blog", "", safe_url, feed.name, guid=guid, title=title)
        items.append({
            "id": iid,
            "source": feed.name,
            "kind": "blog",
            "arxiv_id": "",
            "title": title,
            "authors": authors,
            "summary": summary,
            "url": safe_url,
            "published": published,
            "hf_upvotes": 0,
        })
    return items


def fetch_feed(feed: FeedSpec) -> list[dict]:
    """Fetch and parse one fixed feed via DNS-pinned urlreader._download, paced at 1 req/s."""
    feed_host = (urlparse(feed.feed_url).hostname or "").lower()
    if not feed_host:
        raise urlreader.ReadError("invalid feed URL")
    tools._pace("digest_feed", FEED_GAP_S)
    _, body, _ = urlreader._download(
        feed.feed_url,
        extra_types=urlreader.FEED_TYPES,
        allowed_hosts={feed_host},
        max_bytes=FEED_MAX_BYTES,
        headers=DIGEST_HEADERS,
        only_extra_types=True,
    )
    return parse_feed_xml(body, feed)


def _arxiv_client(page_size: int) -> arxiv.Client:
    """The library itself spaces EVERY request it makes (later pages and its retries of empty or failed pages)
    by delay_seconds, so arXiv's one-request-per-3-seconds rule holds inside a single results() loop too;
    tools._pace before the first request keeps the gap from other arXiv calls in this process."""
    client = arxiv.Client(page_size=page_size, delay_seconds=tools.ARXIV_API_GAP_S, num_retries=2)
    sess = getattr(client, "_session", None)
    if sess is not None and hasattr(sess, "headers"):
        sess.headers["User-Agent"] = USER_AGENT
    return client


def _paper_from_arxiv_result(res, hf_upvotes: int = 0) -> dict | None:
    parsed = tools._parse_arxiv_id(str(getattr(res, "entry_id", "") or ""))
    if not parsed:
        return None
    _, base_id = parsed
    pub = getattr(res, "published", None)
    if isinstance(pub, datetime):
        pub_utc = pub.astimezone(UTC) if pub.tzinfo else pub.replace(tzinfo=UTC)
        pub_str = pub_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        pub_str = ""
    raw_authors = getattr(res, "authors", None) or []
    author_names = ", ".join(getattr(a, "name", str(a)) for a in raw_authors[:5])
    title = clean_text(str(getattr(res, "title", "") or ""), TITLE_MAX_CHARS)
    summary = clean_text(str(getattr(res, "summary", "") or ""), SUMMARY_MAX_CHARS)
    if not title:
        return None
    return {
        "id": base_id,
        "source": "arXiv",
        "kind": "paper",
        "arxiv_id": base_id,
        "title": title,
        "authors": clean_text(author_names, AUTHOR_MAX_CHARS),
        "summary": summary,
        "url": f"https://arxiv.org/abs/{base_id}",
        "published": pub_str,
        "hf_upvotes": max(0, int(hf_upvotes)),
    }


def fetch_arxiv_recent(
    window_hours: int = ARXIV_WINDOW_HOURS,
    max_results: int = ARXIV_MAX_RESULTS,
    now: datetime | None = None,
) -> list[dict]:
    """Fetch new arXiv submissions across ARXIV_CATEGORIES from the last `window_hours`, sorted by
    submittedDate, at most `max_results` in pages of 100, paced with tools._pace('arxiv_api', ARXIV_API_GAP_S)."""
    query = " OR ".join(f"cat:{c}" for c in ARXIV_CATEGORIES)
    cutoff = (now or datetime.now(UTC)) - timedelta(hours=window_hours)
    search = arxiv.Search(
        query=query,
        max_results=min(max_results, ARXIV_MAX_RESULTS),
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    client = _arxiv_client(page_size=ARXIV_PAGE_SIZE)
    tools._pace("arxiv_api", tools.ARXIV_API_GAP_S)
    papers: list[dict] = []
    seen: set[str] = set()
    for res in client.results(search):                  # pages 2-3 are spaced by the client's delay_seconds
        pub = getattr(res, "published", None)
        if isinstance(pub, datetime):
            pub_utc = pub.astimezone(UTC) if pub.tzinfo else pub.replace(tzinfo=UTC)
            if pub_utc < cutoff:
                break
        item = _paper_from_arxiv_result(res)
        if item and item["id"] not in seen:
            seen.add(item["id"])
            papers.append(item)
    return papers


def parse_hf_daily_papers_json(raw_bytes: bytes) -> dict[str, int]:
    """Extract ONLY validated arXiv base IDs and upvote counts from the HF Daily Papers JSON payload.
    All other fields (title, summary, authors, etc.) are ignored; metadata always comes from arXiv."""
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError("HF daily papers payload must be a JSON list")
    upvotes_by_id: dict[str, int] = {}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        paper_obj = entry.get("paper") if isinstance(entry.get("paper"), dict) else entry
        raw_id = paper_obj.get("id")
        if not isinstance(raw_id, str):
            continue
        parsed = tools._parse_arxiv_id(raw_id)
        if not parsed:
            continue
        _, base_id = parsed
        raw_up = paper_obj.get("upvotes")
        if raw_up is None:
            raw_up = entry.get("upvotes")
        try:
            upvotes = max(0, int(raw_up)) if raw_up is not None and not isinstance(raw_up, bool) else 0
        except (TypeError, ValueError):
            upvotes = 0
        upvotes_by_id[base_id] = max(upvotes_by_id.get(base_id, 0), upvotes)
    return upvotes_by_id


def fetch_hf_daily_papers() -> tuple[list[dict], dict[str, int]]:
    """Fetch arXiv IDs + upvotes from HF Daily Papers, then retrieve metadata in ONE arXiv id_list request."""
    _, body, _ = urlreader._download(
        HF_DAILY_PAPERS_URL,
        extra_types=urlreader.JSON_TYPES,
        allowed_hosts=HF_ALLOWED_HOSTS,
        max_bytes=HF_MAX_BYTES,
        headers=DIGEST_HEADERS,
        only_extra_types=True,
    )
    upvotes_map = parse_hf_daily_papers_json(body)
    if not upvotes_map:
        return [], {}
    ids = list(upvotes_map.keys())
    tools._pace("arxiv_api", tools.ARXIV_API_GAP_S)
    client = _arxiv_client(page_size=max(len(ids), 100))
    search = arxiv.Search(id_list=ids)
    papers: list[dict] = []
    seen: set[str] = set()
    for res in client.results(search):
        item = _paper_from_arxiv_result(res)
        if item and item["id"] not in seen:
            item["hf_upvotes"] = upvotes_map.get(item["id"], 0)
            seen.add(item["id"])
            papers.append(item)
    return papers, upvotes_map


def collect_all_sources(
    feeds: tuple[FeedSpec, ...] = FEEDS,
    check_cancel=None,
) -> tuple[list[dict], dict]:
    """Fetch arXiv recent, HF Daily Papers (+ arXiv metadata), and all fixed FEEDS sequentially.
    Logs and continues if individual sources fail; raises RuntimeError only if ALL sources fail."""
    items_by_id: dict[str, dict] = {}
    stats: dict[str, dict] = {}
    succeeded = 0
    total_sources = 2 + len(feeds)

    if check_cancel:
        check_cancel()
    try:
        arx_items = fetch_arxiv_recent()
        for it in arx_items:
            items_by_id[it["id"]] = it
        stats["arXiv"] = {"ok": True, "count": len(arx_items)}
        succeeded += 1
    except Exception as e:
        log.warning("digest source arXiv failed: %s: %s", type(e).__name__, str(e)[:200])
        stats["arXiv"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}

    if check_cancel:
        check_cancel()
    try:
        hf_items, upvotes_map = fetch_hf_daily_papers()
        for it in hf_items:
            if it["id"] in items_by_id:
                items_by_id[it["id"]]["hf_upvotes"] = max(
                    items_by_id[it["id"]].get("hf_upvotes", 0), it.get("hf_upvotes", 0)
                )
            else:
                items_by_id[it["id"]] = it
        for aid, up in upvotes_map.items():
            if aid in items_by_id:
                items_by_id[aid]["hf_upvotes"] = max(items_by_id[aid].get("hf_upvotes", 0), up)
        stats["HF Daily Papers"] = {"ok": True, "count": len(hf_items)}
        succeeded += 1
    except Exception as e:
        log.warning("digest source HF Daily Papers failed: %s: %s", type(e).__name__, str(e)[:200])
        stats["HF Daily Papers"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}

    for feed in feeds:
        if check_cancel:
            check_cancel()
        try:
            feed_items = fetch_feed(feed)
            for it in feed_items:
                items_by_id.setdefault(it["id"], it)
            stats[feed.name] = {"ok": True, "count": len(feed_items)}
            succeeded += 1
        except Exception as e:
            log.warning("digest source %s failed: %s: %s", feed.name, type(e).__name__, str(e)[:200])
            stats[feed.name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}

    if succeeded == 0:
        raise RuntimeError(f"All {total_sources} digest sources failed.")

    return list(items_by_id.values()), {
        "sources_total": total_sources,
        "sources_ok": succeeded,
        "sources_failed": total_sources - succeeded,
        "per_source": stats,
    }


def request_estimate(feeds: tuple[FeedSpec, ...] = FEEDS) -> dict:
    """Static request & model-call estimate for a nightly digest run (makes zero network or model calls)."""
    arxiv_pages = (ARXIV_MAX_RESULTS + ARXIV_PAGE_SIZE - 1) // ARXIV_PAGE_SIZE
    per_source = {
        f"arXiv recent search (pages of {ARXIV_PAGE_SIZE}, <={ARXIV_MAX_RESULTS})": arxiv_pages,
        "arXiv id_list (HF Daily Papers metadata)": 1,
        "Hugging Face Daily Papers JSON": 1,
    }
    for f in feeds:
        per_source[f"Feed: {f.name}"] = 1
    total_http = sum(per_source.values())
    return {
        "per_source_http": per_source,
        "total_http_requests": total_http,
        "model_calls_expected": 2,
        "model_calls_max": 3,
        "embedding_calls": 0,
        "estimated_minutes": "< 3 min",
    }
