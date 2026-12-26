"""Document attachments (PDF, Word, PowerPoint) for chat turns.

Uploaded documents are validated and saved temporarily in ~/.ml_researcher/tmp_files (owner-only 0700).
Before a turn enters the graph, each attached document is parsed via readers.read_sections (text, tables,
charts, slide notes, headings, plus bounded vision OCR/figure descriptions), cached by SHA-256 so retries
after Stop/failure never re-parse, condensed if longer than DOC_DIRECT_CHARS, and wrapped in an untrusted
<attached_file> data block.

Temporary files are cleaned up on discard, when a conversation is forgotten, and automatically by
conversations.sweep_uploads once older than min_age_s.
"""
import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path

from . import hybrid, pdfworker, readers, vision
from .config import DATA_DIR, DOCS_DIR, private_dir, read_json, write_json
from .guards import suspicious
from .lazy import lazy

docx, pptx = lazy("docx"), lazy("pptx")

log = logging.getLogger("ml_researcher.attachments")

DOC_TYPES = ["pdf", "docx", "doc", "pptx", "ppt", "tex", "md", "ipynb", "py", "json", "yaml", "yml"]
CHAT_UPLOAD_TYPES = vision.UPLOAD_TYPES + DOC_TYPES
ALLOWED_TYPES_LABEL = (
    "PDF (.pdf), Word (.docx, .doc), PowerPoint (.pptx, .ppt), "
    "LaTeX/Markdown (.tex, .md), Notebooks & Code (.ipynb, .py, .json, .yaml, .yml), and Images ("
    + ", ".join(f".{ext}" for ext in vision.UPLOAD_TYPES)
    + ")"
)
DOC_DIR = DATA_DIR / "tmp_files"
DOC_CACHE = DATA_DIR / "doc_extracts.json"

MAX_DOC_BYTES = 50 * 1024 * 1024     # 50 MB per uploaded document
DOC_DIRECT_CHARS = 20_000            # ~5k tokens (matches graph.ARTICLE_CHARS): shorter docs go in verbatim
MAX_RAW_DOC_CHARS = 200_000          # cap on raw text passed to multi-part condensing
CHAT_VISION_MAX_PAGES = 12           # max scanned pages / figures captioned live during a single upload
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

_cache_lock = threading.Lock()
_cache: dict[str, str] | None = None


DOC_CACHE_MAX_CHARS = 40_000_000    # ~40 MB of extracts; least recently used evicted first (re-extractable from
                                     # the file, which stays while a conversation references it; captions are cached)


def _extract_cache() -> dict[str, str]:
    global _cache
    if _cache is None:
        _cache = read_json(DOC_CACHE)
    return _cache


def _cache_get(key: str) -> str | None:
    """Cached extract (caller holds _cache_lock); a hit becomes most-recently used (saved with the next write)."""
    cache = _extract_cache()
    if key not in cache:
        return None
    text = cache.pop(key)
    cache[key] = text
    return text


def _cache_put(key: str, text: str) -> None:
    """Store an extract (caller holds _cache_lock), evicting least-recently-used entries over DOC_CACHE_MAX_CHARS."""
    cache = _extract_cache()
    cache.pop(key, None)
    cache[key] = text
    total = sum(len(v) for v in cache.values())
    for old in list(cache):
        if total <= DOC_CACHE_MAX_CHARS or old == key:
            break
        total -= len(cache.pop(old))
    write_json(DOC_CACHE, cache)


def is_document_name(filename: str) -> bool:
    return Path(filename or "").suffix.lower().lstrip(".") in DOC_TYPES


def safe_filename(filename: str) -> str:
    """Display-safe file basename: strips paths, quotes, angle brackets and control characters."""
    base = Path(str(filename or "document").replace("\\", "/")).name
    clean = re.sub(r'[<>:"\'`\x00-\x1f\x7f]+', "_", base)
    clean = " ".join(clean.split())[:120]
    return clean or "document"


def validate_document(blob: bytes, ext: str) -> None:
    """Fast structural check at upload time; raises ValueError with a user-facing message on bad input."""
    ext = ext.lower().lstrip(".")
    if ext not in DOC_TYPES:
        raise ValueError(f"unsupported file type '.{ext}' (supported: {', '.join(DOC_TYPES)})")
    if not blob:
        raise ValueError("file is empty")
    if len(blob) > MAX_DOC_BYTES:
        mb, cap = len(blob) / (1024 * 1024), MAX_DOC_BYTES // (1024 * 1024)
        raise ValueError(f"file is too large ({mb:.1f} MB; max {cap} MB)")
    if ext == "pdf":
        try:
            readers.check_pdf(blob)
        except ValueError:
            raise
        except pdfworker.HelperDied as e:                # its message says why
            raise ValueError(str(e)) from e
        except Exception as e:
            raise ValueError(f"not a readable PDF ({type(e).__name__})") from e
    elif ext == "docx":
        try:
            readers.check_ooxml_zip(blob)
            docx.Document(io.BytesIO(blob))
        except ValueError as e:
            if any(k in str(e).lower() for k in ("bomb", "limit", "too many entries", "invalid entry")):
                raise
            raise ValueError(f"not a readable Word .docx file ({type(e).__name__})") from e
        except Exception as e:
            raise ValueError(f"not a readable Word .docx file ({type(e).__name__})") from e
    elif ext == "pptx":
        try:
            readers.check_ooxml_zip(blob)
            pptx.Presentation(io.BytesIO(blob))
        except ValueError as e:
            if any(k in str(e).lower() for k in ("bomb", "limit", "too many entries", "invalid entry")):
                raise
            raise ValueError(f"not a readable PowerPoint .pptx file ({type(e).__name__})") from e
        except Exception as e:
            raise ValueError(f"not a readable PowerPoint .pptx file ({type(e).__name__})") from e
    elif ext == "doc":
        if not (blob.startswith(_OLE_MAGIC) or blob.lstrip().startswith(b"{\\rtf")):
            raise ValueError("not a readable legacy Word .doc file")
        if not (shutil.which("antiword") or shutil.which("soffice")):
            raise ValueError("reading legacy .doc files needs antiword or LibreOffice installed")
    elif ext == "ppt":
        if not blob.startswith(_OLE_MAGIC):
            raise ValueError("not a readable legacy PowerPoint .ppt file")
        if not shutil.which("soffice"):
            raise ValueError("reading legacy .ppt files needs LibreOffice (soffice) installed")
    elif ext == "ipynb":
        try:
            nb = json.loads(blob.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"not a readable Jupyter .ipynb file ({type(e).__name__})") from e
        if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
            raise ValueError("not a valid Jupyter .ipynb notebook (missing cells)")
    elif ext == "json":
        try:
            json.loads(blob.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"not a readable JSON file ({type(e).__name__})") from e
    elif ext in ("tex", "md", "py", "yaml", "yml"):
        if b"\x00" in blob[:8192]:
            raise ValueError(f"not a readable plain-text .{ext} file (binary data detected)")
        try:
            blob.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"not a UTF-8 .{ext} text file") from e


def save_doc_upload(blob: bytes, filename: str) -> dict:
    """Validate and store an uploaded document in DOC_DIR -> {"path", "name", "ext", "size", "sha"}."""
    name = safe_filename(filename)
    ext = Path(name).suffix.lower().lstrip(".")
    validate_document(blob, ext)
    sha = hashlib.sha256(blob).hexdigest()
    path = private_dir(DOC_DIR) / f"{sha[:24]}.{ext}"
    if path.exists():
        with contextlib.suppress(OSError):
            os.utime(path, None)                     # refresh mtime so an active file isn't swept mid-session
    else:
        path.write_bytes(blob)
    return {"path": str(path), "name": name, "ext": ext, "size": len(blob), "sha": sha}


def save_any_upload(blob: bytes, filename: str) -> tuple[str, str | dict]:
    """Validate file type against CHAT_UPLOAD_TYPES and store as a temporary document or image.
    Raises ValueError naming the allowed file types when an unsupported extension is uploaded."""
    clean_name = safe_filename(filename)
    ext = Path(clean_name).suffix.lower().lstrip(".")
    if not ext:
        raise ValueError(
            f"Unsupported file '{clean_name}' (missing extension). Allowed file types: {ALLOWED_TYPES_LABEL}."
        )
    if ext not in CHAT_UPLOAD_TYPES:
        raise ValueError(
            f"Unsupported file type '.{ext}' ('{clean_name}'). Allowed file types: {ALLOWED_TYPES_LABEL}."
        )
    try:
        if ext in DOC_TYPES:
            return "file", save_doc_upload(blob, clean_name)
        return "image", str(vision.save_upload(blob))
    except ValueError as e:
        msg = str(e)
        raise ValueError(msg if clean_name in msg else f"'{clean_name}': {msg}") from e


def _normalize_item(item: dict | str | Path) -> tuple[Path, str, str]:
    if isinstance(item, dict):
        p = Path(item["path"])
        name = safe_filename(item.get("name") or p.name)
        ext = p.suffix.lower().lstrip(".")           # derive ext strictly from disk path, never caller metadata
        return p, name, ext
    p = Path(item)
    return p, safe_filename(p.name), p.suffix.lower().lstrip(".")


def extract_document(item: dict | str | Path, max_vision_pages: int | None = CHAT_VISION_MAX_PAGES) -> str:
    """Extract structured text from a saved or local PDF/Word/PowerPoint file, cached by SHA-256."""
    from . import codeindex
    path, name, ext = _normalize_item(item)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"document is not a regular file: {name}")
    if codeindex.is_secret_file(path) or codeindex.is_secret_file(Path(name)):
        raise ValueError(f"refused secret file '{name}'")
    if ext not in DOC_TYPES:
        raise ValueError(f"unsupported document type '.{ext}' for {name}")
    if path.stat().st_size > MAX_DOC_BYTES:
        raise ValueError(f"file is too large (limit {MAX_DOC_BYTES // (1024 * 1024)} MB)")
    blob = path.read_bytes()
    validate_document(blob, ext)
    key = hashlib.sha256(blob).hexdigest()
    with _cache_lock:
        if (hit := _cache_get(key)) is not None:
            return hit

    # repair_garbled: chat uploads only (bounded by max_vision_pages); notes indexing never adds those vision calls
    try:
        sections = readers.read_sections(path, max_vision_pages=max_vision_pages, repair_garbled=True)
    except pdfworker.HelperDied as e:
        raise pdfworker.HelperDied(f"'{name}': {e}") from e         # a turn or an agent can have several files
    formatted = []
    for sec, body in sections:
        body = codeindex.redact(body)[0].strip()
        if not body:
            continue
        if sec and not body.startswith(f"[Section: {sec}]"):
            formatted.append(f"[Section: {sec}]\n{body}")
        else:
            formatted.append(body)
    text = "\n\n".join(formatted).strip()
    if text:
        with _cache_lock:
            _cache_put(key, text)
    return text


_PAGE_TAG_RE = re.compile(r"\[Page\s+(\d+)\]", re.I)
_SEC_TAG_RE = re.compile(r"^\[Section:\s*(.+?)\]\s*$", re.M)
_QUERY_PAGE_RE = re.compile(r"\b(?:pages?|pp?\.?)\s*(\d{1,4})(?:\s*[-–to]+\s*(\d{1,4}))?\b", re.I)
_TLDR_RE = re.compile(r"\btl\s*[;/.-]?\s*dr\b", re.I)

_DOC_NOUNS = frozenset((  # noqa: SIM905 - a word list reads better
    "article articles attachment attachments book books chapter chapters deck doc docs document documents "
    "file files handout manuscript note notes notebook notebooks paper papers pdf pdfs presentation "
    "reading report section sections slide slides text texts upload uploads"
).split())

_SUMMARY_WORDS = frozenset((  # noqa: SIM905
    "gist overview recap summarise summarised summarising summarize summarized summarizing summaries summary "
    "synopsis tldr"
).split())

_SUMMARY_PHRASES = (
    "main point",
    "main points",
    "main idea",
    "main ideas",
    "main takeaway",
    "main takeaways",
    "main claim",
    "main claims",
    "key idea",
    "key ideas",
    "key point",
    "key points",
    "key takeaway",
    "key takeaways",
    "big picture",
    "high level",
)

_SUMMARY_FILLER = frozenset((  # noqa: SIM905
    "attached above big brief briefly central claim claims complete concise core detail detailed details "
    "entire following full here high idea ideas key level main major overall picture plain point points "
    "provided quick quickly short simple simply takeaway takeaways terms theme themes uploaded whats whole words"
).split()) | _SUMMARY_WORDS


def _requested_pages(query: str, explicit_page: int = 0) -> set[int]:
    pages: set[int] = {int(explicit_page)} if explicit_page and explicit_page > 0 else set()
    for m in _QUERY_PAGE_RE.finditer(query or ""):
        start = int(m[1])
        end = int(m[2]) if m[2] else start
        if 1 <= start <= end and end - start <= 15:
            pages.update(range(start, end + 1))
    return pages


def is_summary_query(query: str) -> bool:
    """True when `query` asks for a broad whole-document summary/overview without naming pages or a specific topic."""
    if not (query or "").strip() or _requested_pages(query):
        return False
    lowered = _TLDR_RE.sub(" tldr ", (query or "").lower())
    norm = " ".join(re.sub(r"[^a-z0-9\s]+", " ", lowered).split())
    if not norm:
        return False
    tokens = norm.split()
    token_set = set(tokens)
    has_cue = (
        bool(token_set & _SUMMARY_WORDS)
        or any(phrase in norm for phrase in _SUMMARY_PHRASES)
        or ("about" in token_set and bool({"what", "whats"} & token_set))
    )
    if not has_cue:
        return False
    topic_words = [
        t for t in tokens
        if t not in _STOPWORDS and t not in _DOC_NOUNS and t not in _SUMMARY_FILLER
    ]
    return not topic_words


def _build_segments(raw_text: str, seg_chars: int = 1600) -> tuple[list[dict], str]:
    """Split extracted document text into page- and section-tagged segments + a compact Document Outline."""
    segments: list[dict] = []
    cur_sec = ""
    last_page = 1
    outline_entries: list[str] = []
    seen_outline: set[str] = set()

    for block in re.split(r"\n\s*\n", raw_text):
        block = block.strip()
        if not block:
            continue
        if sm := _SEC_TAG_RE.match(block):
            cur_sec = sm[1].strip()
            block = block[sm.end():].strip()
        found_pages = [int(x) for x in _PAGE_TAG_RE.findall(block)]
        if found_pages:
            last_page = found_pages[-1]
        if cur_sec and cur_sec not in seen_outline:
            seen_outline.add(cur_sec)
            p_lbl = f" (p. {found_pages[0] if found_pages else last_page})" if "[Page " in raw_text else ""
            outline_entries.append(f"{cur_sec}{p_lbl}")
        if not block:
            continue
        if segments and len(segments[-1]["text"]) + len(block) + 2 <= seg_chars and segments[-1]["section"] == cur_sec:
            segments[-1]["text"] += f"\n\n{block}"
            for pno in found_pages:
                if pno not in segments[-1]["pages"]:
                    segments[-1]["pages"].append(pno)
        else:
            for i in range(0, len(block), seg_chars):
                piece = block[i:i + seg_chars]
                p_list = [int(x) for x in _PAGE_TAG_RE.findall(piece)] or [last_page]
                segments.append({
                    "idx": len(segments),
                    "section": cur_sec,
                    "pages": p_list,
                    "text": piece,
                })

    outline = " | ".join(outline_entries[:40])[:1600]
    return segments, outline


_STOPWORDS = frozenset((  # noqa: SIM905 - a word list reads better
    "a an and are as at be but by can could did do does for from had has have how i if in into is it its me "
    "my of on or our please say said should so some tell than that the their them then there these they this "
    "those to us was we were what when where which while who why will with would you your about again also "
    "any just more most explain show give mean means such only other same very thanks thank "
    "attached brief briefly describe discuss entire full main key overall page pages pp provided quick "
    "quickly review whole"
).split()) | _DOC_NOUNS | _SUMMARY_WORDS


# Tokens of select_pdf_page_images' visual trigger words (figure, table, equation, matrix, derivation, proof, ...):
# they say the user wants to SEE something, not WHAT it is about, so they never count as topic overlap.
_VISUAL_WORD = re.compile(
    r"^(?:figs?|figures?|diagrams?|plots?|charts?|tables?|eqs?|equations?|matrix|matrices|deriv\w*|proofs?"
    r"|formula[es]?)$"
)


def _distinctive_tokens(query: str, docs: list[str]) -> set[str]:
    """Query words worth matching on: not stopwords, >= 3 chars (or a number), and present in at most half the
    passages, so 'the' or a word on every page (e.g. 'model' in an ML paper) can't select passages by itself."""
    cand = {t for t in hybrid.tokenize(query) if t not in _STOPWORDS and (len(t) >= 3 or t.isdigit())}
    if not cand:
        return set()
    doc_sets = [set(hybrid.tokenize(d)) for d in docs]
    n = len(doc_sets)
    out = set()
    for t in cand:
        df = sum(t in s for s in doc_sets)
        if df and (n <= 3 or df * 2 <= n):
            out.add(t)
    return out


def retrieve_document_passages(
    raw_text: str,
    query: str,
    budget_chars: int = DOC_DIRECT_CHARS,
    explicit_page: int = 0,
    neighbors: int = 1,
    strict: bool = False,
) -> tuple[str, int, bool]:
    """Question-targeted BM25 + page/section-boosted retrieval over all segments of a long document.
    strict=True (follow-up turns): match only on distinctive query words, so small talk or a question that shares
    nothing specific with the document adds no passages. Returns (passages_with_outline, n_selected, matched)."""
    segments, outline = _build_segments(raw_text)
    if not segments:
        return "", 0, False

    req_pages = _requested_pages(query, explicit_page)
    is_generic = not req_pages and (not (query or "").strip() or is_summary_query(query or ""))
    if is_generic:
        return "", 0, False

    ids = [s["idx"] for s in segments]
    docs = [f"{s['section']}\n{s['text']}" for s in segments]
    page_num_tokens = {str(p) for p in req_pages}
    query_for_kw = _QUERY_PAGE_RE.sub(" ", query or "") if req_pages else (query or "")
    if strict:
        distinct = _distinctive_tokens(query_for_kw, docs) - page_num_tokens
        if not distinct and not req_pages:
            return "", 0, False
        kw_query = " ".join(sorted(distinct))
    elif req_pages:
        kw_query = " ".join(
            t for t in hybrid.tokenize(query_for_kw) if t not in page_num_tokens and t not in _STOPWORDS
        )
    else:
        kw_query = query_for_kw
    kw = hybrid.KeywordIndex(ids, docs)
    bm25_top = kw.top(kw_query, min(len(segments), 20)) if kw_query.strip() else []
    bm25_rank = {idx: rank for rank, idx in enumerate(bm25_top, 1)}
    q_tokens = set(hybrid.tokenize(kw_query))

    scored: list[tuple[float, int]] = []
    for seg in segments:
        idx = seg["idx"]
        score = 0.0
        if req_pages and req_pages.intersection(seg["pages"]):
            score += 10.0
        if idx in bm25_rank:
            score += 1.0 / (4 + bm25_rank[idx])
        sec_tokens = set(hybrid.tokenize(seg["section"]))
        if q_tokens and sec_tokens:
            overlap = len(q_tokens & sec_tokens)
            if overlap:
                score += 0.25 * overlap
        if score > 0:
            scored.append((score, idx))

    if not scored:
        return "", 0, False

    scored.sort(key=lambda item: (-item[0], item[1]))
    header = f"[Document outline]\n{outline}\n\n" if outline else ""
    avail = max(2000, budget_chars - len(header))

    chosen: set[int] = set()
    used = 0
    for _, center in scored:
        window = [center] + [
            nb for delta in range(1, neighbors + 1) for nb in (center - delta, center + delta)
            if 0 <= nb < len(segments)
        ]
        for idx in window:
            if idx in chosen:
                continue
            cost = len(segments[idx]["text"]) + 80
            if chosen and used + cost > avail:
                continue
            chosen.add(idx)
            used += cost
        if used >= avail * 0.9:
            break

    ordered = sorted(chosen)
    blocks = []
    for idx in ordered:
        seg = segments[idx]
        loc_parts = []
        if seg["section"]:
            loc_parts.append(seg["section"])
        if seg["pages"] and "[Page " in raw_text:
            p_str = (f"p. {seg['pages'][0]}" if len(seg["pages"]) == 1
                     else f"pp. {seg['pages'][0]}-{seg['pages'][-1]}")
            loc_parts.append(p_str)
        hdr = f"[Passage {idx + 1}/{len(segments)}" + (f" — {' · '.join(loc_parts)}" if loc_parts else "") + "]"
        blocks.append(f"{hdr}\n{seg['text']}")
    return (header + "\n\n".join(blocks)).strip()[:budget_chars], len(ordered), True


def stratified_document_sample(raw_text: str, max_chars: int = MAX_RAW_DOC_CHARS) -> tuple[str, int]:
    """Build a whole-document stratified sample (<= `max_chars`) containing `[Document outline]` plus evenly spread
    passages from every top-level section in document order, preserving `[Section: ...]` and `[Page N]` tags."""
    segments, outline = _build_segments(raw_text)
    if not segments:
        return raw_text[:max_chars], 0

    header = f"[Document outline]\n{outline}\n\n" if outline else ""
    if len(header) >= max_chars:
        return header[:max_chars], 1
    avail = max_chars - len(header)

    raw_secs = [s["section"].strip() for s in segments if s["section"].strip()]
    groups: dict[str, list[dict]] = {}
    if raw_secs:
        top_distinct = {s.split(" > ", 1)[0].strip() for s in raw_secs if s.split(" > ", 1)[0].strip()}
        full_distinct = set(raw_secs)
        use_top_prefix = len(top_distinct) >= 3 or len(top_distinct) == len(full_distinct)
        for seg in segments:
            sec = seg["section"].strip()
            key = (sec.split(" > ", 1)[0].strip() if use_top_prefix else sec) or "Front matter"
            groups.setdefault(key, []).append(seg)
    else:
        n_buckets = min(20, max(4, round(len(raw_text) / 25_000)))
        n_buckets = min(n_buckets, len(segments))
        for i, seg in enumerate(segments):
            b_idx = min(n_buckets - 1, (i * n_buckets) // len(segments))
            groups.setdefault(f"Part {b_idx + 1}", []).append(seg)

    group_items = list(groups.items())
    n_sections = len(group_items)

    def _seg_cost(seg: dict) -> int:
        sec = seg["section"].strip()
        return len(seg["text"]) + (len(sec) + 16 if sec else 4)

    totals = [sum(_seg_cost(s) for s in g_segs) for _, g_segs in group_items]
    alloc = [0] * n_sections
    remaining = set(range(n_sections))
    rem_budget = avail
    while remaining:
        share = max(1, rem_budget // len(remaining))
        under = [k for k in remaining if totals[k] <= share]
        if not under:
            for k in remaining:
                alloc[k] = share
            break
        for k in under:
            alloc[k] = totals[k]
            rem_budget -= totals[k]
            remaining.remove(k)

    picked: list[tuple[int, str, str]] = []
    for k, (_key, g_segs) in enumerate(group_items):
        budget_k = max(1, alloc[k])
        avg_c = max(1, totals[k] // len(g_segs))
        want = min(len(g_segs), max(1, budget_k // avg_c))
        if want == 1:
            cand_indices = [0]
        elif want >= len(g_segs):
            cand_indices = list(range(len(g_segs)))
        else:
            cand_indices = sorted({round(j * (len(g_segs) - 1) / (want - 1)) for j in range(want)})

        used_k = 0
        took_any = False
        for gi in cand_indices:
            seg = g_segs[gi]
            sec = seg["section"].strip()
            sec_overhead = len(sec) + 16 if sec else 4
            txt = seg["text"]
            cost = len(txt) + sec_overhead
            if not took_any and cost > budget_k:
                trim_len = max(80, budget_k - sec_overhead)
                picked.append((seg["idx"], sec, txt[:trim_len]))
                break
            if took_any and used_k + cost > budget_k:
                continue
            picked.append((seg["idx"], sec, txt))
            used_k += cost
            took_any = True

    picked.sort(key=lambda item: item[0])
    blocks: list[str] = []
    used_total = len(header)
    last_sec = None
    for _idx, sec, txt in picked:
        prefix = f"[Section: {sec}]\n" if sec and sec != last_sec else ""
        piece = f"{prefix}{txt}"
        sep_len = 2 if blocks else 0
        if used_total + sep_len + len(piece) > max_chars:
            room = max_chars - used_total - sep_len
            if room > len(prefix) + 80:
                blocks.append(piece[:room])
            break
        blocks.append(piece)
        used_total += sep_len + len(piece)
        if sec:
            last_sec = sec

    return (header + "\n\n".join(blocks))[:max_chars], n_sections


def prepare_document_block(
    item: dict | str | Path,
    index: int = 1,
    condense_fn=None,
    query: str = "",
) -> tuple[str, dict]:
    """Build (<attached_file ...>...</attached_file>, metadata_dict) ready to append to a turn's HumanMessage.
    Short documents (<= DOC_DIRECT_CHARS) go in verbatim. Long documents use zero-LLM question-targeted retrieval
    across the ENTIRE document when the question targets specific content/pages, falling back to multi-part
    condensing (using a whole-document stratified sample when > MAX_RAW_DOC_CHARS) for broad summary requests."""
    path, name, ext = _normalize_item(item)
    sha = item.get("sha") if isinstance(item, dict) else None
    if not sha and path.is_file():
        with contextlib.suppress(OSError):
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = extract_document(item)
    total_chars = len(raw)
    if hits := suspicious(raw):
        log.warning("prompt-injection-like text in attached file %s: %s", name, hits, extra={"json_fields": {
            "event": "prompt_injection_flag", "where": "attached file", "file": name, "matches": hits}})

    if not raw:
        body = "(no extractable text could be read from this file)"
        coverage = "empty (0 characters extracted)"
    elif total_chars <= DOC_DIRECT_CHARS:
        body = raw
        coverage = f"full text ({total_chars:,} characters)"
    else:
        # strict: only distinctive words (or named pages) select passages; broad summary requests go to condensing
        targeted_body, n_sel, matched = retrieve_document_passages(raw, query, budget_chars=DOC_DIRECT_CHARS,
                                                                   strict=True)
        if matched and targeted_body:
            body = targeted_body
            coverage = (
                f"outline + {n_sel} verbatim passages matched to your question "
                f"(searched full {total_chars:,} characters)"
            )
        else:
            if total_chars > MAX_RAW_DOC_CHARS:
                source_for_condense, n_sections = stratified_document_sample(raw, max_chars=MAX_RAW_DOC_CHARS)
            else:
                source_for_condense, n_sections = raw, 0
            body, n_parts = "", 0
            if condense_fn is not None:
                try:
                    body, n_parts = condense_fn(source_for_condense)
                except Exception as e:
                    log.warning("could not condense attached file %s: %s", name, e, extra={"json_fields": {
                        "event": "doc_condense_failed", "file": name, "error": str(e)[:200]}})
            if n_sections:
                if body:
                    parts_note = f", {n_parts} parts" if n_parts else ""
                    coverage = (
                        f"condensed from a sample across {n_sections} sections "
                        f"({len(source_for_condense):,} of {total_chars:,} characters{parts_note})"
                    )
                else:
                    body = source_for_condense[:DOC_DIRECT_CHARS]
                    coverage = (
                        f"sample across {n_sections} sections "
                        f"({len(body):,} of {total_chars:,} characters)"
                    )
            elif body and n_parts:
                coverage = f"condensed claims & verified quotes from {n_parts} parts ({total_chars:,} characters)"
            else:
                body = source_for_condense[:DOC_DIRECT_CHARS]
                coverage = f"first {len(body):,} of {total_chars:,} characters"

    block = f'<attached_file n={index} name="{name}" type="{ext}" coverage="{coverage}">\n{body}\n</attached_file>'
    meta = {"name": name, "path": str(path), "ext": ext, "chars": total_chars, "coverage": coverage}
    if sha:
        meta["sha"] = sha
    return block, meta


def _cached_or_disk_text(meta: dict) -> str:
    """Recover full extracted text for an attached file from DOC_CACHE (by sha) or disk if still inside DOC_DIR."""
    sha = meta.get("sha") if isinstance(meta, dict) else None
    if sha:
        with _cache_lock:
            if (hit := _cache_get(sha)) is not None:
                return hit
    p_str = meta.get("path") if isinstance(meta, dict) else str(meta or "")
    if p_str and (valid := _in_doc_dir(p_str)) is not None:
        with contextlib.suppress(Exception):
            return extract_document({**meta, "path": str(valid)} if isinstance(meta, dict) else valid)
    return ""


def search_attached_files(files: list, query: str, page: int = 0, max_chars: int = 12_000) -> str:
    """Retrieve verbatim passages matching `query` (or `page`) across attached documents in a conversation.
    Broad summary follow-ups return empty so `answer` uses the conversation's existing summary."""
    if not page and is_summary_query(query):
        return ""
    # The same document attached on several turns is searched once (by content hash, else path): otherwise its
    # passages were repeated once per attachment and each copy got only a fraction of the budget
    unique: dict[str, dict] = {}
    for meta in files or []:
        if isinstance(meta, dict) and (key := meta.get("sha") or meta.get("path")):
            unique.setdefault(key, meta)
    files = list(unique.values())
    if not files:
        return ""
    per_file = max(3000, max_chars // max(1, len(files)))
    results = []
    for meta in files:
        if not isinstance(meta, dict):
            continue
        raw = _cached_or_disk_text(meta)
        if not raw or (len(raw) <= DOC_DIRECT_CHARS and not page):
            continue
        body, n_sel, matched = retrieve_document_passages(raw, query, budget_chars=per_file, explicit_page=page,
                                                          strict=True)
        if matched and body:
            name = safe_filename(meta.get("name", "document"))
            results.append(
                f'<attached_file_passages name="{name}" matched_passages="{n_sel}">\n{body}\n</attached_file_passages>'
            )
    return "\n\n".join(results)


def select_pdf_page_images(files: list, query: str = "", max_pages: int = 2) -> list[dict]:
    """Render up to `max_pages` multimodal PNG image blocks for attached PDFs when the user names specific pages
    or when pages contain garbled TeX math / dense figures that benefit from direct visual inspection."""
    blocks: list[dict] = []
    if not files or max_pages <= 0:
        return blocks
    req_pages = sorted(_requested_pages(query))
    if not req_pages and is_summary_query(query):
        return blocks
    visual_pat = r"\b(?:fig(?:ure)?|diagram|plot|chart|table|eq(?:uation)?|matrix|deriv\w*|proof|formula)\b"
    wants_visual = bool(re.search(visual_pat, query or "", re.I))
    for meta in files:
        if len(blocks) >= max_pages or not isinstance(meta, dict):
            break
        path = _in_doc_dir(meta.get("path", ""))
        if path is None or path.suffix.lower() != ".pdf":
            continue
        try:
            total = readers.pdf_page_count(path)
            candidates = [p for p in req_pages if 1 <= p <= total]
            if not candidates:
                # Pages with garbled math or figures are only sent when they are about THIS question. The topic
                # words are the question's non-trivial words minus the visual trigger words themselves, so
                # "the derivation of X" needs a page about X, not just any page containing "derivation". A
                # question with no topic words ("explain the derivation") keeps the most interesting pages.
                topic = {t for t in hybrid.tokenize(query or "")
                         if t not in _STOPWORDS and len(t) >= 3 and not _VISUAL_WORD.match(t)}
                ranked = []
                for rank, pno in enumerate(readers.pdf_interesting_pages(path, limit=max(4, max_pages * 3))):
                    page_txt = readers.pdf_page_text(path, pno)
                    if not (readers.has_garbled_math(page_txt) or wants_visual):
                        continue
                    overlap = len(topic & set(hybrid.tokenize(page_txt))) if topic else 1
                    if overlap:
                        ranked.append((-overlap, rank, pno))
                candidates = [pno for *_, pno in sorted(ranked)]
            for pno in candidates:
                if len(blocks) >= max_pages:
                    break
                png = readers.pdf_page_png(path, pno, dpi=130)
                blocks.append({
                    "type": "image",                 # LangChain standard image block, same keys as
                    "mime_type": "image/png",        # vision.image_block ("base64", not "data": Gemini's
                    "base64": base64.b64encode(png).decode("ascii"),   # converter rejects "data")
                })
        except Exception as e:
            log.warning("could not render PDF snapshot for %s: %s", path.name, e)
    return blocks


def promote_to_notes(file_meta: dict, notes_dir: Path | None = None, store=None) -> dict:
    """Copy an attached document inside DOC_DIR into `<DOCS_DIR>/Imported` and upsert into the Notes vector store."""
    if not isinstance(file_meta, dict) or not file_meta.get("path"):
        raise ValueError("missing document path")
    src = _in_doc_dir(file_meta["path"])
    if src is None:
        raise ValueError(f"file is no longer on disk: {file_meta.get('name', Path(str(file_meta['path'])).name)}")
    name = safe_filename(file_meta.get("name") or src.name)
    suffix = src.suffix.lower()
    if suffix not in readers.EXTS:
        raise ValueError(
            f"only note formats ({', '.join(sorted(readers.EXTS))}) can be added to the Notes index"
        )
    if Path(name).suffix.lower() != suffix:
        name = f"{Path(name).stem}{suffix}"
    if src.stat().st_size > MAX_DOC_BYTES:
        raise ValueError(f"file is too large (limit {MAX_DOC_BYTES // (1024 * 1024)} MB)")
    blob = src.read_bytes()
    validate_document(blob, suffix.lstrip("."))
    sha = hashlib.sha256(blob).hexdigest()
    target_dir = Path(notes_dir or DOCS_DIR) / "Imported"
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / name
    if dest.is_symlink():
        raise ValueError(f"refused symlink destination: {dest.name}")
    if dest.exists():
        existing_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        if existing_sha != sha:
            dest = target_dir / f"{Path(name).stem}_{sha[:8]}{suffix}"
            if dest.is_symlink():
                raise ValueError(f"refused symlink destination: {dest.name}")
    if new := not dest.exists():
        import tempfile
        fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=".import_", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
            os.replace(tmp_name, dest)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
    if store is None:
        from . import vectordb as store
    try:
        chunks = store.upsert_file(dest, dest.stat().st_mtime)
    except pdfworker.HelperDied:         # don't leave it: every ingest run would lose time on it and fail
        if new:
            dest.unlink(missing_ok=True)
        raise
    log.info("promoted %s to notes (%d chunks)", dest.name, chunks, extra={"json_fields": {
        "event": "promote_to_notes", "file": dest.name, "path": str(dest), "chunks": chunks}})
    return {"path": str(dest), "name": dest.name, "chunks": chunks}


def _in_doc_dir(path: str | Path) -> Path | None:
    """Resolved regular file path directly inside DOC_DIR; never touches symlinks or files outside DOC_DIR."""
    if not path:
        return None
    try:
        raw = Path(path)
        if ".." in raw.parts or raw.is_symlink():
            return None
        p = raw.resolve()
        root = DOC_DIR.resolve()
        return p if p.parent == root and not p.is_symlink() and p.is_file() else None
    except (OSError, ValueError):
        return None


def delete_doc_uploads(paths) -> int:
    """Delete temporary uploaded documents inside DOC_DIR and purge their cached extracts."""
    gone, shas = 0, set()
    for raw in paths:
        target = raw.get("path") if isinstance(raw, dict) else raw
        if not target or (p := _in_doc_dir(target)) is None:
            continue
        with contextlib.suppress(OSError):
            shas.add(hashlib.sha256(p.read_bytes()).hexdigest())
        p.unlink(missing_ok=True)
        gone += 1
    if shas:
        with _cache_lock:
            cache = _extract_cache()
            stale = [k for k in cache if k in shas]
            for k in stale:
                del cache[k]
            if stale:
                write_json(DOC_CACHE, cache)
    return gone


def all_doc_uploads() -> list[Path]:
    return sorted(p for p in DOC_DIR.glob("*") if not p.is_symlink() and p.is_file()) if DOC_DIR.exists() else []
