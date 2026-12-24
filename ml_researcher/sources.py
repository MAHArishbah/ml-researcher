"""Sources & research trace helpers for the persistent Sources panel under each reply.

Briefs cite notes as "(3routestoFisher.pdf)" and code as "train.py :: fit". cited() finds every indexed file
name that occurs in a reply (local string matching, no model calls); group_urls() and build_turn_trace()
assemble verified external URLs (Papers, GitHub, Videos, Web), local passages, attached files, and step
timings so every reply retains its full provenance across Streamlit reruns and app restarts.
"""
import re
from collections import defaultdict
from pathlib import PurePath
from urllib.parse import urlparse

from .guards import filter_urls, find_urls, norm_url

MIN_NAME = 5                         # ignore very short names ("a.py") that would match by accident
PAPER_HOSTS = (
    "arxiv.org",
    "openreview.net",
    "proceedings.neurips.cc",
    "proceedings.mlr.press",
    "aclanthology.org",
    "openaccess.thecvf.com",
    "jmlr.org",
)


def name_index(paths) -> dict:
    """file name -> [paths], for every indexed file (two folders may hold the same name)."""
    out = defaultdict(list)
    for p in paths:
        name = PurePath(p).name
        if len(name) >= MIN_NAME and "." in name:
            out[name].append(p)
    return dict(out)


def cited(text: str, names: dict) -> list:
    """[(name, [paths])] of indexed files named in text, in order of first mention. A name must stand alone:
    "model.py" doesn't match inside "my_model.py"."""
    found = []
    for name, paths in names.items():
        if name not in text:                 # plain search first: ~1,400 regexes per reply took ~0.5 s per redraw
            continue
        m = re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", text)
        if m:
            found.append((m.start(), name, paths))
    return [(name, paths) for _, name, paths in sorted(found)]


def passages(hits: list, paths: list) -> list:
    """The passages (from a turn's source_hits) that came from these files, each passage once."""
    seen, out = set(), []
    for h in hits or []:
        key = (h.get("path"), h.get("chunk"), h.get("line"))
        if h.get("path") in paths and key not in seen:
            seen.add(key)
            out.append(h)
    return out


def is_safe_http_url(url: str) -> bool:
    parts = urlparse((url or "").strip())
    return parts.scheme in ("https", "http") and bool(parts.netloc)


def classify_url(url: str) -> str:
    """Bucket a verified URL into 'Papers', 'GitHub', 'Videos', or 'Web' ('' if invalid/non-http)."""
    u = (url or "").strip()
    if not is_safe_http_url(u):
        return ""
    parts = urlparse(u)
    host = parts.netloc.lower().removeprefix("www.")
    if any(host == d or host.endswith("." + d) for d in PAPER_HOSTS):
        return "Papers"
    if host == "huggingface.co" and parts.path.startswith("/papers/"):
        return "Papers"
    if host == "github.com" or host.endswith(".github.com"):
        return "GitHub"
    if host in ("youtube.com", "m.youtube.com", "youtu.be") or host.endswith(".youtube.com"):
        return "Videos"
    return "Web"


def group_urls(urls: list) -> dict[str, list[str]]:
    """Group verified http(s) URLs into {'Papers': [...], 'GitHub': [...], 'Videos': [...], 'Web': [...]}."""
    buckets: dict[str, list[str]] = {"Papers": [], "GitHub": [], "Videos": [], "Web": []}
    seen: set[str] = set()
    for raw in urls or []:
        if not isinstance(raw, str):
            continue
        clean = raw.strip().rstrip(".,;:!?)")
        if not is_safe_http_url(clean):
            continue
        # Keep distinct YouTube timestamp deep links while deduplicating identical targets
        dedupe_key = clean.lower() if "&t=" in clean.lower() or "?t=" in clean.lower() else norm_url(clean)
        if dedupe_key in seen:
            continue
        cat = classify_url(clean)
        if cat:
            seen.add(dedupe_key)
            buckets[cat].append(clean)
    return {k: v for k, v in buckets.items() if v}


def build_turn_trace(
    steps: list,
    by_node: list,
    state_values: dict,
    attached_files: list | None = None,
    reply_text: str = "",
) -> dict:
    """Assemble a compact, strictly URL-verified trace dictionary to persist on the turn's AIMessage."""
    route = state_values.get("route") or ""
    compact_steps = [
        {"node": s.get("node", ""), "status": s.get("status", "ok"), "duration_ms": s.get("duration_ms")}
        for s in (steps or []) if isinstance(s, dict) and s.get("node")
    ]
    compact_files = [
        {k: f[k] for k in ("name", "path", "ext", "chars", "coverage") if k in f}
        for f in (attached_files or []) if isinstance(f, dict) and f.get("name")
    ]

    if route == "research":
        allowed = list(state_values.get("allowed_urls") or [])
        if state_values.get("page_url"):
            allowed.append(state_values["page_url"])
        allowed = [u for u in allowed if isinstance(u, str) and is_safe_http_url(u)]

        def _verified_only(candidates: list) -> list[str]:
            out = []
            for u in candidates or []:
                if not isinstance(u, str) or not is_safe_http_url(u):
                    continue
                _, removed = filter_urls(u, allowed)
                if not removed and u not in out:
                    out.append(u)
            return out

        reply_links = _verified_only([u.rstrip(".,;:!?)") for u in find_urls(reply_text)])
        all_links = list(dict.fromkeys(reply_links + _verified_only(allowed)))

        clean_by_node = []
        for entry in by_node or []:
            if not isinstance(entry, dict):
                continue
            found = entry.get("found") or {}
            v_links = _verified_only(found.get("links") or [])
            v_files = [str(x) for x in (found.get("files") or []) if x]
            if v_links or v_files:
                clean_by_node.append({"node": entry.get("node", ""), "found": {"links": v_links, "files": v_files}})

        compact_hits = []
        seen_hits = set()
        for h in state_values.get("source_hits") or []:
            if not isinstance(h, dict) or not h.get("path"):
                continue
            hkey = (h.get("path"), h.get("chunk"), h.get("line"))
            if hkey in seen_hits:
                continue
            seen_hits.add(hkey)
            keep = ("name", "path", "chunk", "symbol", "line", "rel_path", "section", "page")
            compact_hits.append({**{k: h[k] for k in keep if k in h}, "text": str(h.get("text", ""))[:1200]})
    else:
        # Answer / export turns: reply_text was already scrubbed by graph._only_known_links
        all_links = list(dict.fromkeys(
            u.rstrip(".,;:!?)") for u in find_urls(reply_text) if is_safe_http_url(u.rstrip(".,;:!?)"))
        ))
        clean_by_node = []
        compact_hits = []

    return {
        "route": route,
        "steps": compact_steps,
        "by_node": clean_by_node,
        "links": all_links,
        "source_hits": compact_hits[:30],
        "attached_files": compact_files,
    }
