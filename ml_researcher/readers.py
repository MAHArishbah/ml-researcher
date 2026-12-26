import ast
import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config
from .lazy import lazy
from .pdfworker import in_helper, working
from .vision import caption, prepare

docx, pymupdf = lazy("docx"), lazy("pymupdf")       # ~5 s to import: loaded when the first document is read

EXTS = {".pdf", ".docx", ".doc", ".md", ".pptx", ".ppt"}
SKIP_DIRS = {"venv", "env", "site-packages", "node_modules", "__pycache__",
             "ml_researcher", "System Volume Information"}
CHUNK, OVERLAP = 1500, 300
WALK_THREADS = 8      # folders listed at once (waiting on the disk, not the CPU)

MIN_TEXT = 200        # less text than this -> treat as scanned page
VISION_MAX_PAGES = 150
CACHE_PAGES = 4       # empty MuPDF's cache of decoded pictures (up to 256 MB) every this many pages
MIN_IMG_FRAC = 0.08   # image covering >8% of the page counts as a real figure
MIN_DRAWINGS = 50     # vector paths beyond the PDF's baseline -> probably a chart/diagram

_MD_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_DOCX_HEADING = re.compile(r"heading\s*(\d+)", re.I)
_PDF_NUM_HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,2})\s+([A-Z][^\n]{2,80})\s*$")
_LATEX_HEADING = re.compile(r"^\s*\\(part|chapter|section|subsection|subsubsection)\*?\{([^{}\n]{1,120})\}")
_LATEX_LEVEL = {"part": 1, "chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3}
_GARBLED_MATH = re.compile(r"[\ue000-\uf8ff\ufffd\x00-\x08\x0e-\x1f]")
GARBLED_MIN_HITS = 4       # real broken math fonts leave ~8 per page; stray control chars in prose leave 1-2
GARBLED_VISION_MAX = 4     # per document: pages transcribed by vision ONLY because their math glyphs are broken
_TABLE_CAPTION = re.compile(r"\b(?:table|tab\.)\s*[0-9IVXivx]", re.I)
MIN_GRID_RULES = 3         # >= this many horizontal AND vertical rules: a ruled grid worth find_tables()
MIN_HRULES = 10            # or this many horizontal rules alone (booktabs tables continued without a caption)
_ATOMIC_BLOCK = re.compile(
    r"```[\s\S]*?```|~~~[\s\S]*?~~~"
    r"|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]"
    r"|\\begin\{(?P<env>equation|align|aligned|gather|multline|eqnarray)\*?\}[\s\S]*?\\end\{(?P=env)\*?\}"
)
_ATOM_TOKEN = re.compile(r"\x00ATOM(\d+)\x00")


def to_wsl_path(raw: str) -> Path:
    """Accept 'E:\\AI_ML\\Notes' or '/mnt/e/AI_ML/Notes'; return a resolved Linux path."""
    m = re.match(r"^([A-Za-z]):[\\/]?(.*)$", raw)
    if m and os.name != "nt":
        raw = f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return Path(raw).expanduser().resolve()


def _list_dir(folder: str) -> tuple[list, list]:
    """(subfolders to visit, supported files) of one folder. Links are not followed, to folders or to files: one in a
    downloaded folder could point at a private file elsewhere. An unreadable folder counts as empty."""
    folders, files = [], []
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                if e.is_symlink():
                    continue
                try:
                    is_dir = e.is_dir()
                except OSError:
                    is_dir = False
                if is_dir:
                    if e.name not in SKIP_DIRS and not e.name.startswith("."):
                        folders.append(e.path)
                elif Path(e.name).suffix.lower() in EXTS and not e.name.startswith("~$"):  # ~$ = Office lock files
                    files.append(Path(e.path))
    except OSError:
        return [], []
    return folders, files


def walk(root: Path):
    """Yield every supported file under root, skipping SKIP_DIRS and hidden folders, in os.walk's order.
    Folders are listed in parallel: on a Windows drive under WSL, 2,558 of them take ~30 s one by one and ~3 s so."""
    listed, level = {}, [str(root)]
    with ThreadPoolExecutor(WALK_THREADS) as ex:
        while level:
            listed.update(zip(level, ex.map(_list_dir, level), strict=True))
            level = [d for folder in level for d in listed[folder][0]]
    todo = [str(root)]
    while todo:
        folders, files = listed[todo.pop()]
        yield from files
        todo += reversed(folders)


def _push_heading(stack: list[tuple[int, str]], level: int, title: str) -> str:
    clean = " ".join(title.split())[:80]
    if clean:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, clean))
    return " > ".join(dict.fromkeys(t for _, t in stack[-3:]))[:160]


def _append_section(out: list[tuple[str, str]], sec: str, text: str) -> None:
    if not text or not text.strip():
        return
    if out and out[-1][0] == sec:
        out[-1] = (sec, f"{out[-1][1]}\n\n{text}")
    else:
        out.append((sec, text))


def has_garbled_math(text: str, min_hits: int | None = None) -> bool:
    """Detect broken TeX/PDF glyph mappings (Private Use Area / replacement / control chars) where equation text
    is corrupted. Needs GARBLED_MIN_HITS such characters on the page: a stray one or two in prose doesn't count."""
    need = GARBLED_MIN_HITS if min_hits is None else min_hits
    return len(_GARBLED_MATH.findall(text or "")) >= need


def _needs_vision(page, text: str, extra_drawings: int, check_garbled: bool = True) -> bool:
    if len(text) < MIN_TEXT or (check_garbled and has_garbled_math(text)):
        return True
    return _has_figure(page, extra_drawings)


def _has_figure(page, extra_drawings: int) -> bool:
    """A large raster image or many vector paths beyond the document's baseline (a chart or diagram)."""
    area = page.rect.width * page.rect.height
    if area <= 0:
        return False
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.width * r.height / area > MIN_IMG_FRAC:
            return True
    return extra_drawings > MIN_DRAWINGS


def _maybe_table(page, text: str) -> bool:
    """Cheap gate (~12 ms) before the slow find_tables() (~300 ms/page): a 'Table N' caption on the page, a ruled
    grid (>= 3 horizontal and >= 3 vertical rules), or many horizontal rules (a continued booktabs table).
    Measured on the user's PDFs: passes ~26% of pages and keeps 19 of 21 pages where find_tables finds a table."""
    if _TABLE_CAPTION.search(text or ""):
        return True
    h = v = 0
    try:
        for path in page.get_cdrawings():
            for item in path.get("items") or ():
                if item[0] == "re":
                    h += 2
                    v += 2
                elif item[0] == "l":
                    (x1, y1), (x2, y2) = item[1], item[2]
                    if abs(y1 - y2) < 1 and abs(x1 - x2) > 20:
                        h += 1
                    elif abs(x1 - x2) < 1 and abs(y1 - y2) > 8:
                        v += 1
            if (h >= MIN_GRID_RULES and v >= MIN_GRID_RULES) or h >= MIN_HRULES:
                return True
    except Exception:
        return False
    return False


def _extract_pdf_tables(page, page_no: int, text: str | None = None) -> str:
    """Extract >=2x2 structured tables on a PDF page as Markdown pipe tables (skips pages without table signs)."""
    if not _maybe_table(page, page.get_text() if text is None else text):
        return ""
    try:
        finder = page.find_tables()
        raw_tables = getattr(finder, "tables", None) or []
    except Exception:
        return ""
    blocks = []
    for tbl in raw_tables:
        try:
            rows = tbl.extract()
        except Exception:
            continue
        if not rows or len(rows) < 2 or len(rows[0]) < 2:
            continue
        raw_cleaned = [[" ".join(str(c or "").split()) for c in row] for row in rows]
        width = max(len(r) for r in raw_cleaned)
        padded = [(r + [""] * width)[:width] for r in raw_cleaned]
        # Drop spacer columns that are completely empty across all rows
        keep_cols = [c for c in range(width) if any(r[c] for r in padded)]
        if len(keep_cols) < 2:
            continue
        cleaned = [[r[c] for c in keep_cols] for r in padded]
        if sum(bool(c) for c in cleaned[0]) < 2:
            continue
        cols = len(cleaned[0])
        header = "| " + " | ".join(cleaned[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(cols)) + " |"
        body = ["| " + " | ".join(r) + " |" for r in cleaned[1:] if any(r)]
        if body:
            blocks.append(f"[Table on page {page_no}]\n" + "\n".join([header, sep, *body]))
    return "\n\n".join(blocks)


def _pages(doc):
    for page in doc:
        working()
        yield page


def _pdf_doc_sections(doc, max_vision_pages: int | None = None,
                      repair_garbled: bool = False) -> list[tuple[str, str]]:
    """repair_garbled: also send pages whose math glyphs are broken to vision (OCR, at most GARBLED_VISION_MAX per
    document). Chat uploads only: notes indexing keeps its old vision budget (scanned pages and figures)."""
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur = ""
    vision_used = 0
    allow_vision = len(doc) <= VISION_MAX_PAGES if max_vision_pages is None else max_vision_pages > 0
    toc = doc.get_toc(simple=True)
    by_page: dict[int, list[tuple[int, str]]] = {}
    for entry in toc:
        if len(entry) >= 3 and entry[2] >= 1:
            by_page.setdefault(int(entry[2]), []).append((int(entry[0]), str(entry[1])))
    scan_drawings = allow_vision and len(doc) <= VISION_MAX_PAGES
    drawings = [len(pg.get_drawings()) for pg in _pages(doc)] if scan_drawings else [0] * len(doc)
    base = min(drawings, default=0)     # plainest page = template/background paths
    garbled_used = 0
    for n, page in enumerate(_pages(doc), 1):
        if n % CACHE_PAGES == 0:
            pymupdf.TOOLS.store_shrink(100)
        # content-stream order: sort=True would interleave the paragraphs of two-column papers
        text = page.get_text().strip()
        tables_md = _extract_pdf_tables(page, n, text)
        if tables_md:
            text = f"{text}\n\n{tables_md}".strip() if text else tables_md
        can_caption = allow_vision and (max_vision_pages is None or vision_used < max_vision_pages)
        if can_caption:
            scanned = len(text) < MIN_TEXT
            figure = not scanned and _has_figure(page, drawings[n - 1] - base)
            # broken math glyphs alone: transcribe (math as LaTeX) on at most GARBLED_VISION_MAX pages per document
            garbled = (repair_garbled and not scanned and not figure and garbled_used < GARBLED_VISION_MAX
                       and has_garbled_math(text))
            if scanned or figure or garbled:
                vision_used += 1
                garbled_used += garbled
                png = page.get_pixmap(dpi=110).tobytes("png")
                cap = caption(png, "image/png", ctx=text, ocr=scanned or garbled)
                if cap:
                    if scanned:
                        text = cap
                    elif garbled:
                        text = f"[Page {n} transcribed from the page image: its math glyphs are garbled]\n{cap}"
                        if tables_md and tables_md not in cap:
                            text = f"{text}\n\n{tables_md}"
                    else:
                        text = f"{text}\n\n[Figure description, page {n}]\n{cap}"
        if not text:
            continue
        page_tag = f"[Page {n}]"
        if toc:
            for lvl, title in by_page.get(n, ()):
                cur = _push_heading(stack, lvl, title)
            _append_section(out, cur, f"{page_tag}\n{text}")
        else:
            buf: list[str] = []
            tagged = False
            for line in text.splitlines():
                m = _PDF_NUM_HEADING.match(line)
                if m:
                    if buf:
                        chunk_txt = "\n".join(buf)
                        _append_section(out, cur, chunk_txt if tagged else f"{page_tag}\n{chunk_txt}")
                        tagged = True
                        buf = []
                    cur = _push_heading(stack, m[1].count(".") + 1, f"{m[1]} {m[2]}")
                buf.append(line)
            if buf:
                chunk_txt = "\n".join(buf)
                _append_section(out, cur, chunk_txt if tagged else f"{page_tag}\n{chunk_txt}")
    return out


def _give_memory_back() -> None:
    """Reading a large PDF leaves hundreds of MB free inside the process that the C library keeps for later; return
    it to the system. Nothing in use is touched. Linux (glibc) only, a no-op elsewhere."""
    with contextlib.suppress(Exception):
        ctypes.CDLL(None).malloc_trim(0)


@in_helper(lambda sections: [tuple(s) for s in sections])
def _pdf_sections(p: Path, max_vision_pages: int | None = None,
                  repair_garbled: bool = False) -> list[tuple[str, str]]:
    try:
        with pymupdf.open(p) as doc:
            return _pdf_doc_sections(doc, max_vision_pages=max_vision_pages, repair_garbled=repair_garbled)
    finally:
        _give_memory_back()


@in_helper(lambda r: (r[0], [tuple(s) for s in r[1]]))
def pdf_bytes_sections(blob: bytes, max_vision_pages: int | None = 0) -> tuple[str, list[tuple[str, str]]]:
    """Parse PDF bytes into (metadata_title, [(section_breadcrumb, text)]) for /read and arXiv PDF fallback."""
    try:
        with pymupdf.open(stream=blob, filetype="pdf") as doc:
            title = (doc.metadata or {}).get("title", "") or ""
            return title, _pdf_doc_sections(doc, max_vision_pages=max_vision_pages)
    finally:
        _give_memory_back()


@in_helper()
def check_pdf(blob: bytes) -> None:
    """Raises ValueError for a PDF that needs a password or has no pages, the library's own error if it can't be
    opened."""
    with pymupdf.open(stream=blob, filetype="pdf") as doc:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ValueError("PDF is password-protected")
        if len(doc) == 0:
            raise ValueError("PDF has no pages")


@in_helper()
def pdf_page_count(p: Path) -> int:
    with pymupdf.open(p) as doc:
        return len(doc)


@in_helper()
def pdf_page_png(p: Path, page_no: int, dpi: int = 140) -> bytes:
    """Render a 1-based PDF page to PNG bytes (clamped to valid range)."""
    with pymupdf.open(p) as doc:
        if len(doc) == 0:
            raise ValueError("PDF has no pages")
        idx = min(max(int(page_no) - 1, 0), len(doc) - 1)
        return doc[idx].get_pixmap(dpi=dpi).tobytes("png")


@in_helper()
def pdf_page_text(p: Path, page_no: int) -> str:
    """Extract text (+ Markdown tables) for a single 1-based PDF page."""
    with pymupdf.open(p) as doc:
        if len(doc) == 0:
            return ""
        idx = min(max(int(page_no) - 1, 0), len(doc) - 1)
        page = doc[idx]
        text = page.get_text().strip()
        tbl = _extract_pdf_tables(page, idx + 1, text)
        return f"{text}\n\n{tbl}".strip() if tbl else text


@in_helper()
def pdf_interesting_pages(p: Path, limit: int = 4) -> list[int]:
    """1-based page numbers with garbled math glyphs, figures, or complex vector diagrams."""
    hits: list[tuple[int, int]] = []
    with pymupdf.open(p) as doc:
        drawings = [len(pg.get_drawings()) for pg in _pages(doc)] if len(doc) <= VISION_MAX_PAGES else [0] * len(doc)
        base = min(drawings, default=0)
        for n, page in enumerate(_pages(doc), 1):
            text = page.get_text().strip()
            score = 0
            if has_garbled_math(text):
                score += 3
            if len(text) < MIN_TEXT:
                score += 2
            area = page.rect.width * page.rect.height
            if area > 0 and any(
                pymupdf.Rect(info["bbox"]).width * pymupdf.Rect(info["bbox"]).height / area > MIN_IMG_FRAC
                for info in page.get_image_info()
            ):
                score += 2
            if drawings[n - 1] - base > MIN_DRAWINGS:
                score += 1
            if score > 0:
                hits.append((score, n))
    hits.sort(key=lambda item: (-item[0], item[1]))
    return [page_no for _, page_no in hits[:limit]]


def _read_pdf(p: Path) -> str:
    return "\n\n".join(t for _, t in _pdf_sections(p))


OOXML_MAX_ENTRIES = 2000
OOXML_MAX_UNCOMPRESSED = 200 * 1024 * 1024   # 200 MB uncompressed ceiling for .docx/.pptx archives
OOXML_MAX_RATIO = 100.0
PPTX_MAX_GROUP_DEPTH = 16
MAX_CONVERTER_STDOUT = 50 * 1024 * 1024      # 50 MB stdout cap for antiword/soffice


def check_ooxml_zip(source: bytes | Path) -> None:
    """Reject ZIP bombs in .docx/.pptx archives before python-docx/python-pptx decompresses them in-process."""
    import io
    import zipfile
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    try:
        with zipfile.ZipFile(buf) as zf:
            infos = zf.infolist()
            if len(infos) > OOXML_MAX_ENTRIES:
                raise ValueError(f"archive has too many entries ({len(infos)}; max {OOXML_MAX_ENTRIES})")
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                if info.file_size < 0 or info.compress_size < 0:
                    raise ValueError("archive contains invalid entry sizes")
                total_uncompressed += info.file_size
                total_compressed += max(info.compress_size, 1)
                if total_uncompressed > OOXML_MAX_UNCOMPRESSED:
                    raise ValueError(
                        f"archive uncompressed size exceeds {OOXML_MAX_UNCOMPRESSED // (1024 * 1024)} MB limit"
                    )
                if info.file_size > 1024 * 1024 and (info.file_size / max(info.compress_size, 1)) > OOXML_MAX_RATIO:
                    raise ValueError("archive rejected by compression-ratio bomb guard")
            if total_uncompressed > 1024 * 1024 and (total_uncompressed / max(total_compressed, 1)) > OOXML_MAX_RATIO:
                raise ValueError("archive rejected by compression-ratio bomb guard")
    except zipfile.BadZipFile as e:
        raise ValueError("not a valid Office ZIP archive") from e


def _pptx_shapes(shapes, texts: list, imgs: list, _depth: int = 0):
    if _depth > PPTX_MAX_GROUP_DEPTH:
        return
    from pptx.shapes.autoshape import Shape
    from pptx.shapes.graphfrm import GraphicFrame
    from pptx.shapes.group import GroupShape
    from pptx.shapes.picture import Picture
    for sh in shapes:
        if isinstance(sh, GroupShape):
            _pptx_shapes(sh.shapes, texts, imgs, _depth + 1)
        elif isinstance(sh, Picture):
            imgs.append((sh.image.blob, sh.image.content_type))
        elif isinstance(sh, GraphicFrame) and sh.has_table:
            for row in sh.table.rows:
                texts.append(" | ".join(c.text for c in row.cells))
        elif isinstance(sh, GraphicFrame) and sh.has_chart:
            for plot in sh.chart.plots:  # native charts: use the real data, no vision needed
                cats = list(plot.categories)
                for s in plot.series:
                    pairs = ", ".join(f"{c}={v}" for c, v in zip(cats, s.values, strict=False))
                    texts.append(f"{s.name}: {pairs}")
        elif isinstance(sh, Shape) and sh.has_text_frame:
            texts.append(sh.text_frame.text)


def _pptx_sections(p: Path, max_vision_pages: int | None = None) -> list[tuple[str, str]]:
    from pptx import Presentation
    check_ooxml_zip(p)
    slides = []
    for slide in Presentation(str(p)).slides:
        title = ""
        if slide.shapes.title and slide.shapes.title.has_text_frame:
            title = " ".join(slide.shapes.title.text.split())[:80]
        texts, imgs = [], []
        _pptx_shapes(slide.shapes, texts, imgs)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            texts.append(slide.notes_slide.notes_text_frame.text)
        slides.append((title, texts, imgs))
    counts = Counter(hashlib.sha256(b).hexdigest() for _, _, imgs in slides for b, _ in imgs)
    out: list[tuple[str, str]] = []
    vision_used = 0
    for n, (title, texts, imgs) in enumerate(slides, 1):
        body = "\n".join(t for t in texts if t.strip())
        for blob, mime in imgs:
            if max_vision_pages is not None and vision_used >= max_vision_pages:
                break
            if counts[hashlib.sha256(blob).hexdigest()] >= 3:  # same image on 3+ slides = template logo
                continue
            img = prepare(blob, mime)
            if img:
                vision_used += 1
                if cap := caption(*img, ctx=body):
                    body += f"\n\n[Image on slide {n}]\n{cap}"
        sec = f"Slide {n}: {title}" if title else f"Slide {n}"
        out.append((sec, f"[Slide {n}]\n{body}"))
    return out


def _read_pptx(p: Path) -> str:
    return "\n\n".join(t for _, t in _pptx_sections(p))


def _docx_sections(p: Path, max_vision_pages: int | None = None) -> list[tuple[str, str]]:
    from docx.table import Table
    check_ooxml_zip(p)
    d = docx.Document(str(p))
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur = ""
    recent: list[str] = []
    vision_used = 0
    for block in d.iter_inner_content():
        if isinstance(block, Table):
            tbl = "\n".join(" | ".join(c.text for c in row.cells) for row in block.rows)
            _append_section(out, cur, tbl)
            recent.append(tbl)
            continue
        txt = block.text.strip()
        if txt:
            style = getattr(getattr(block, "style", None), "name", "") or ""
            if style.lower() == "title":
                cur = _push_heading(stack, 1, txt)
            elif m := _DOCX_HEADING.search(style):
                cur = _push_heading(stack, int(m[1]), txt)
            _append_section(out, cur, block.text)
            recent.append(block.text)
        for rid in block._p.xpath(".//a:blip/@r:embed"):  # images anchored in this paragraph
            if max_vision_pages is not None and vision_used >= max_vision_pages:
                break
            part = d.part.related_parts[rid]
            img = prepare(part.blob, part.content_type)
            if img:
                vision_used += 1
                if cap := caption(*img, ctx="\n".join(recent[-3:])):
                    _append_section(out, cur, f"[Image]\n{cap}")
    return out


def _read_docx(p: Path) -> str:
    return "\n\n".join(t for _, t in _docx_sections(p))


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown (or plain text) into [(breadcrumb, section_text)], ignoring # lines inside code fences."""
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur, buf, fence = "", [], None
    for line in text.splitlines():
        fm = _MD_FENCE.match(line)
        if fm:
            marker = fm[1][0]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
        elif fence is None and (hm := _MD_HEADING.match(line)):
            if buf:
                _append_section(out, cur, "\n".join(buf))
                buf = []
            cur = _push_heading(stack, len(hm[1]), hm[2])
        buf.append(line)
    if buf:
        _append_section(out, cur, "\n".join(buf))
    return out or [("", text)]


def _group_memory_mb(group: int) -> float:
    """Memory in use by every process of a group, swapped-out parts included (0 on a system without /proc)."""
    total = 0
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):         # it has just ended
            if int(stat.read_text(errors="replace").rpartition(")")[2].split()[2]) == group:
                status = (stat.parent / "status").read_text(errors="replace")
                total += sum(map(int, re.findall(r"^Vm(?:RSS|Swap):\s*(\d+) kB", status, re.M)))
    return total / 1024


def _run_converter(cmd: list, timeout: float) -> tuple[int, str]:
    """(exit code, output) of a program that opens an old Office file. The file can be damaged or malicious, so the
    program and all it started end with this call, or once they need more memory than one PDF may (PDF_MEMORY_MB)."""
    name = Path(cmd[0]).name
    end = time.monotonic() + timeout
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL,
                                start_new_session=True, env=config.minimal_subprocess_env())
        try:
            while True:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(0.1)
                    break
                if 0 < config.PDF_MEMORY_MB < _group_memory_mb(proc.pid):
                    raise RuntimeError(f"{name} needed over {config.PDF_MEMORY_MB:,} MB of memory for this file "
                                       "(PDF_MEMORY_MB in .env sets this limit)")
                if out.tell() > MAX_CONVERTER_STDOUT:
                    raise RuntimeError(f"{name} output exceeded {MAX_CONVERTER_STDOUT // (1024 * 1024)} MB limit")
                if time.monotonic() > end:
                    raise RuntimeError(f"{name} got stuck on this file (over {timeout:.0f} s)")
        finally:
            if hasattr(os, "killpg"):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)       # soffice is a script: the real work is in its children
            elif proc.poll() is None:
                proc.kill()
            proc.wait()
        out.seek(0)
        return proc.returncode, out.read(MAX_CONVERTER_STDOUT).decode("utf-8", errors="ignore")


def _convert_office(p: Path, to: str, folder: str) -> Path:
    """Convert an old Office file with LibreOffice, with its own settings folder: otherwise a LibreOffice that is
    already open would do the work, outside the limits."""
    code, _ = _run_converter(["soffice", f"-env:UserInstallation={(Path(folder) / 'profile').as_uri()}", "--headless",
                              "--convert-to", to, "--outdir", folder, str(p)], timeout=300)
    if code:
        raise RuntimeError(f"LibreOffice could not convert this file (exit code {code})")
    return Path(folder) / f"{p.stem}.{to}"


def _read_legacy_doc(p: Path, max_vision_pages: int | None = None) -> list[tuple[str, str]]:
    """Read legacy .doc via antiword, falling back to headless LibreOffice (.doc -> .docx) if needed."""
    if shutil.which("antiword"):
        code, text = _run_converter(["antiword", str(p)], timeout=120)
        if code == 0 and text.strip():
            return markdown_sections(text)
    if shutil.which("soffice"):
        with tempfile.TemporaryDirectory() as tmp:
            converted = _convert_office(p, "docx", tmp)
            if converted.exists():
                return _docx_sections(converted, max_vision_pages=max_vision_pages)
    if not shutil.which("antiword") and not shutil.which("soffice"):
        raise RuntimeError("antiword or LibreOffice not installed (sudo apt-get install antiword)")
    return []


def latex_sections(text: str) -> list[tuple[str, str]]:
    """Split LaTeX .tex source on \\section / \\subsection headings while keeping math blocks intact."""
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur, buf = "", []
    for line in text.splitlines():
        if hm := _LATEX_HEADING.match(line):
            if buf:
                _append_section(out, cur, "\n".join(buf))
                buf = []
            cur = _push_heading(stack, _LATEX_LEVEL.get(hm[1], 2), hm[2])
        buf.append(line)
    if buf:
        _append_section(out, cur, "\n".join(buf))
    return out or [("", text)]


def notebook_sections(raw: str) -> list[tuple[str, str]]:
    """Extract [(heading, text)] from a Jupyter .ipynb notebook, dropping base64 images and redacting secrets."""
    from .codeindex import redact

    nb = json.loads(raw)
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur = "Notebook"
    for idx, cell in enumerate(nb.get("cells") or [], 1):
        ctype = cell.get("cell_type", "")
        raw_src = cell.get("source") or []
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        src, _ = redact(src.strip())
        if not src:
            continue
        if ctype == "markdown":
            for sec, body in markdown_sections(src):
                if sec:
                    cur = _push_heading(stack, 1, sec)
                _append_section(out, cur, body)
        elif ctype == "code":
            outs = []
            for o in cell.get("outputs") or []:
                txt = o.get("text") or (o.get("data") or {}).get("text/plain")
                if txt:
                    s = "".join(txt) if isinstance(txt, list) else str(txt)
                    s, _ = redact(s.strip())
                    if s:
                        outs.append(s[:400])
            block = f"[Cell {idx}]\n```python\n{src}\n```"
            if outs:
                block += "\nOutput:\n```\n" + "\n".join(outs)[:600] + "\n```"
            _append_section(out, cur, block)
    return out


def python_sections(source: str) -> list[tuple[str, str]]:
    """Split a Python .py file by top-level functions/classes (AST) with secret redaction."""
    from .codeindex import redact

    clean, _ = redact(source)
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return [("Module", f"```python\n{clean}\n```")] if clean.strip() else []
    lines = clean.splitlines()
    out: list[tuple[str, str]] = []
    cursor = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            if start > cursor:
                header = "\n".join(lines[cursor:start]).strip()
                if header:
                    _append_section(out, "Module header", f"```python\n{header}\n```")
            end = getattr(node, "end_lineno", node.lineno)
            body = "\n".join(lines[start:end]).strip()
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            _append_section(out, f"{kind} {node.name} (line {start + 1})", f"```python\n{body}\n```")
            cursor = end
    if cursor < len(lines):
        tail = "\n".join(lines[cursor:]).strip()
        if tail:
            _append_section(out, "Module", f"```python\n{tail}\n```")
    return out or ([("Module", f"```python\n{clean}\n```")] if clean.strip() else [])


def read_sections(p: Path, max_vision_pages: int | None = None,
                  repair_garbled: bool = False) -> list[tuple[str, str]]:
    """Extract [(section_breadcrumb, text)] from any supported document."""
    from .codeindex import redact

    s = p.suffix.lower()
    if s == ".pdf":
        return _pdf_sections(p, max_vision_pages=max_vision_pages, repair_garbled=repair_garbled)
    if s == ".docx":
        return _docx_sections(p, max_vision_pages=max_vision_pages)
    if s in (".pptx", ".ppt"):
        if s == ".ppt":
            if not shutil.which("soffice"):
                raise RuntimeError("LibreOffice not installed (sudo apt-get install libreoffice-impress)")
            with tempfile.TemporaryDirectory() as tmp:
                return read_sections(_convert_office(p, "pptx", tmp), max_vision_pages=max_vision_pages)
        return _pptx_sections(p, max_vision_pages=max_vision_pages)
    if s == ".doc":
        return _read_legacy_doc(p, max_vision_pages=max_vision_pages)
    raw = p.read_text(encoding="utf-8", errors="ignore")
    if s == ".tex":
        return latex_sections(raw)
    if s == ".ipynb":
        return notebook_sections(raw)
    if s == ".py":
        return python_sections(raw)
    if s in (".json", ".yaml", ".yml"):
        clean, _ = redact(raw)
        lang = "json" if s == ".json" else "yaml"
        return [(p.name, f"```{lang}\n{clean.strip()}\n```")] if clean.strip() else []
    return markdown_sections(raw)


def read_file(p: Path) -> str:
    s = p.suffix.lower()
    if s in (".pdf", ".docx", ".pptx", ".ppt", ".doc"):
        return "\n\n".join(t for _, t in read_sections(p) if t)
    return p.read_text(encoding="utf-8", errors="ignore")


def _split_atomic(block: str):
    """Oversized code fence or multi-line display equation (> CHUNK): split on line boundaries, not mid-token."""
    buf, size = [], 0
    for line in block.splitlines():
        if len(line) > CHUNK:
            if buf:
                yield "\n".join(buf)
                buf, size = [], 0
            for i in range(0, len(line), CHUNK):
                yield line[i:i + CHUNK]
            continue
        if buf and size + len(line) + 1 > CHUNK:
            yield "\n".join(buf)
            buf, size = [], 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        yield "\n".join(buf)


def _split_prose(para: str):
    """Split oversized prose into sentence-packed pieces <= CHUNK."""
    buff = ""
    for sent in re.split(r"(?<=[.!?])\s+", para):
        if not sent:
            continue
        if len(sent) > CHUNK:
            if buff:
                yield buff
                buff = ""
            for i in range(0, len(sent), CHUNK):
                yield sent[i:i + CHUNK]
            continue
        if buff and len(buff) + len(sent) + 1 > CHUNK:
            yield buff
            buff = ""
        buff = f"{buff} {sent}".strip()
    if buff:
        yield buff


def _split_long(para: str, atoms: list[str] | None = None):
    """Split an oversized paragraph while keeping display math and fenced code blocks atomic."""
    if not atoms or "\x00ATOM" not in para:
        yield from _split_prose(para)
        return
    parts = _ATOM_TOKEN.split(para)                 # [prose0, idx0, prose1, idx1, ..., proseN]
    buff = ""
    for k, part in enumerate(parts):
        if k % 2 == 1:                              # atomic math / code block
            atom = atoms[int(part)]
            if len(atom) > CHUNK:
                if buff:
                    yield buff
                    buff = ""
                yield from _split_atomic(atom)
            elif buff and len(buff) + len(atom) + 1 > CHUNK:
                yield buff
                buff = atom
            else:
                sep = "\n" if ("\n" in buff or "\n" in atom) else " "
                buff = f"{buff}{sep}{atom}".strip() if buff else atom
        else:
            if not part.strip():
                continue
            for piece in _split_prose(part.strip()):
                if buff and len(buff) + len(piece) + 1 > CHUNK:
                    yield buff
                    buff = ""
                buff = f"{buff} {piece}".strip() if buff else piece
    if buff:
        yield buff


def _units(text: str) -> list[str]:
    """Paragraph/block units <= CHUNK, keeping display equations and code fences intact across blank lines."""
    atoms: list[str] = []

    def mask(m: re.Match) -> str:
        atoms.append(m[0])
        return f"\x00ATOM{len(atoms) - 1}\x00"

    masked = _ATOMIC_BLOCK.sub(mask, text)
    def restore(s: str) -> str:
        return _ATOM_TOKEN.sub(lambda m: atoms[int(m[1])], s)
    units: list[str] = []
    for raw_para in re.split(r"\n\s*\n", masked):
        raw_para = raw_para.strip()
        if not raw_para:
            continue
        restored = restore(raw_para)
        if len(restored) < CHUNK:
            units.append(restored)
        else:
            units.extend(_split_long(raw_para, atoms))
    return units


def section_chunks(sections: list[tuple[str, str]]):
    """Yield (chunk_text, breadcrumb) pairs packed up to CHUNK with OVERLAP."""
    tagged = [(sec, u) for sec, body in sections for u in _units(body)]
    buf: list[tuple[str, str]] = []
    size = 0
    for sec, u in tagged:
        if buf and size + len(u) > CHUNK:
            piece = "\n\n".join(x for _, x in buf)
            if len(piece) > 100:
                crumb = " ; ".join(dict.fromkeys(s for s, _ in buf if s))[:180]
                yield piece, crumb
            keep: list[tuple[str, str]] = []
            k = 0
            for item in reversed(buf):
                if k + len(item[1]) > OVERLAP:
                    break
                keep.insert(0, item)
                k += len(item[1])
            buf, size = keep, k
        buf.append((sec, u))
        size += len(u) + 2
    piece = "\n\n".join(x for _, x in buf)
    if len(piece) > 100:
        crumb = " ; ".join(dict.fromkeys(s for s, _ in buf if s))[:180]
        yield piece, crumb


def chunks(text: str):
    for piece, _ in section_chunks([("", text)]):
        yield piece
