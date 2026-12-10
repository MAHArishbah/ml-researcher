"""Document attachments (PDF, Word, PowerPoint) for chat turns.

Uploaded documents are validated and saved temporarily in ~/.ml_researcher/tmp_files (owner-only 0700).
Before a turn enters the graph, each attached document is parsed via readers.read_sections (text, tables,
charts, slide notes, headings, plus bounded vision OCR/figure descriptions), cached by SHA-256 so retries
after Stop/failure never re-parse, condensed if longer than DOC_DIRECT_CHARS, and wrapped in an untrusted
<attached_file> data block.

Temporary files are cleaned up on discard, when a conversation is forgotten, and automatically by
conversations.sweep_uploads once older than min_age_s.
"""
import contextlib
import hashlib
import io
import logging
import os
import re
import shutil
import threading
from pathlib import Path

import docx
import pymupdf
from pptx import Presentation

from . import readers, vision
from .config import DATA_DIR, private_dir, read_json, write_json
from .guards import suspicious

log = logging.getLogger("ml_researcher.attachments")

DOC_TYPES = ["pdf", "docx", "doc", "pptx", "ppt"]
CHAT_UPLOAD_TYPES = vision.UPLOAD_TYPES + DOC_TYPES
ALLOWED_TYPES_LABEL = (
    "PDF (.pdf), Word (.docx, .doc), PowerPoint (.pptx, .ppt), and Images ("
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


def _extract_cache() -> dict[str, str]:
    global _cache
    if _cache is None:
        _cache = read_json(DOC_CACHE)
    return _cache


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
            with pymupdf.open(stream=blob, filetype="pdf") as doc:
                if doc.is_encrypted and not doc.authenticate(""):
                    raise ValueError("PDF is password-protected")
                if len(doc) == 0:
                    raise ValueError("PDF has no pages")
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"not a readable PDF ({type(e).__name__})") from e
    elif ext == "docx":
        try:
            docx.Document(io.BytesIO(blob))
        except Exception as e:
            raise ValueError(f"not a readable Word .docx file ({type(e).__name__})") from e
    elif ext == "pptx":
        try:
            Presentation(io.BytesIO(blob))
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


def save_doc_upload(blob: bytes, filename: str) -> dict:
    """Validate and store an uploaded document in DOC_DIR. Returns metadata dict {"path", "name", "ext", "size"}."""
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
    return {"path": str(path), "name": name, "ext": ext, "size": len(blob)}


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
        ext = (item.get("ext") or p.suffix.lstrip(".")).lower()
        return p, name, ext
    p = Path(item)
    return p, safe_filename(p.name), p.suffix.lower().lstrip(".")


def extract_document(item: dict | str | Path, max_vision_pages: int | None = CHAT_VISION_MAX_PAGES) -> str:
    """Extract structured text from a saved or local PDF/Word/PowerPoint file, cached by SHA-256."""
    path, name, ext = _normalize_item(item)
    if ext not in DOC_TYPES:
        raise ValueError(f"unsupported document type '.{ext}' for {name}")
    blob = path.read_bytes()
    validate_document(blob, ext)
    key = hashlib.sha256(blob).hexdigest()
    with _cache_lock:
        cache = _extract_cache()
        if key in cache:
            return cache[key]

    sections = readers.read_sections(path, max_vision_pages=max_vision_pages)
    formatted = []
    for sec, body in sections:
        body = body.strip()
        if not body:
            continue
        if sec and sec not in body[:200]:
            formatted.append(f"[Section: {sec}]\n{body}")
        else:
            formatted.append(body)
    text = "\n\n".join(formatted).strip()
    if text:
        with _cache_lock:
            cache = _extract_cache()
            cache[key] = text
            write_json(DOC_CACHE, cache)
    return text


def prepare_document_block(item: dict | str | Path, index: int = 1, condense_fn=None) -> tuple[str, dict]:
    """Build (<attached_file ...>...</attached_file>, metadata_dict) ready to append to a turn's HumanMessage."""
    path, name, ext = _normalize_item(item)
    raw = extract_document(item)
    total_chars = len(raw)
    if hits := suspicious(raw):
        log.warning("prompt-injection-like text in attached file %s: %s", name, hits, extra={"json_fields": {
            "event": "prompt_injection_flag", "where": "attached file", "file": name, "matches": hits}})

    if not raw:
        body = "(no extractable text could be read from this file)"
        coverage = "empty (0 characters extracted)"
    else:
        capped = raw[:MAX_RAW_DOC_CHARS]
        truncated = total_chars > MAX_RAW_DOC_CHARS
        if len(capped) <= DOC_DIRECT_CHARS:
            body = capped
            coverage = (f"full text ({total_chars:,} characters)" if not truncated
                        else f"first {len(body):,} of {total_chars:,} characters")
        else:
            body, n_parts = "", 0
            if condense_fn is not None:
                try:
                    body, n_parts = condense_fn(capped)
                except Exception as e:
                    log.warning("could not condense attached file %s: %s", name, e, extra={"json_fields": {
                        "event": "doc_condense_failed", "file": name, "error": str(e)[:200]}})
            if body and n_parts:
                coverage = f"condensed claims & verified quotes from {n_parts} parts ({total_chars:,} characters)"
                if truncated:
                    coverage += f"; first {MAX_RAW_DOC_CHARS:,} characters read"
            else:
                body = capped[:DOC_DIRECT_CHARS]
                coverage = f"first {len(body):,} of {total_chars:,} characters"

    block = f'<attached_file n={index} name="{name}" type="{ext}" coverage="{coverage}">\n{body}\n</attached_file>'
    meta = {"name": name, "path": str(path), "ext": ext, "chars": total_chars, "coverage": coverage}
    return block, meta


def _in_doc_dir(path: str | Path) -> Path | None:
    """Resolved path only if it lives directly inside DOC_DIR; never touches user files outside DOC_DIR."""
    try:
        p = Path(path).resolve()
        root = DOC_DIR.resolve()
    except OSError:
        return None
    return p if p.parent == root and p.is_file() else None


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
    return sorted(DOC_DIR.glob("*")) if DOC_DIR.exists() else []
