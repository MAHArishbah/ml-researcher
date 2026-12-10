import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import docx
import pymupdf
from docx.table import Table
from pptx import Presentation
from pptx.shapes.autoshape import Shape
from pptx.shapes.graphfrm import GraphicFrame
from pptx.shapes.group import GroupShape
from pptx.shapes.picture import Picture

from .vision import caption, prepare

EXTS = {".pdf", ".docx", ".doc", ".md", ".pptx", ".ppt"}
SKIP_DIRS = {"venv", "env", "site-packages", "node_modules", "__pycache__",
             "ml_researcher", "System Volume Information"}
CHUNK, OVERLAP = 1500, 300

MIN_TEXT = 200        # less text than this -> treat as scanned page
VISION_MAX_PAGES = 150
MIN_IMG_FRAC = 0.08   # image covering >8% of the page counts as a real figure
MIN_DRAWINGS = 50     # vector paths beyond the PDF's baseline -> probably a chart/diagram

_MD_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_DOCX_HEADING = re.compile(r"heading\s*(\d+)", re.I)
_PDF_NUM_HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,2})\s+([A-Z][^\n]{2,80})\s*$")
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


def walk(root: Path):
    """Yield every supported file under root, skipping SKIP_DIRS and hidden folders."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for f in filenames:
            if Path(f).suffix.lower() in EXTS and not f.startswith("~$"):  # ~$ = Office lock files
                yield Path(dirpath) / f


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


def _needs_vision(page, text: str, extra_drawings: int) -> bool:
    if len(text) < MIN_TEXT:
        return True
    area = page.rect.width * page.rect.height
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.width * r.height / area > MIN_IMG_FRAC:
            return True
    return extra_drawings > MIN_DRAWINGS


def _pdf_sections(p: Path, max_vision_pages: int | None = None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur = ""
    vision_used = 0
    with pymupdf.open(p) as doc:
        allow_vision = len(doc) <= VISION_MAX_PAGES if max_vision_pages is None else max_vision_pages > 0
        toc = doc.get_toc(simple=True)
        by_page: dict[int, list[tuple[int, str]]] = {}
        for entry in toc:
            if len(entry) >= 3 and entry[2] >= 1:
                by_page.setdefault(int(entry[2]), []).append((int(entry[0]), str(entry[1])))
        scan_drawings = allow_vision and len(doc) <= VISION_MAX_PAGES
        drawings = [len(pg.get_drawings()) for pg in doc] if scan_drawings else [0] * len(doc)
        base = min(drawings, default=0)     # plainest page = template/background paths
        for n, page in enumerate(doc, 1):
            text = page.get_text().strip()
            can_caption = allow_vision and (max_vision_pages is None or vision_used < max_vision_pages)
            if can_caption and _needs_vision(page, text, drawings[n - 1] - base):
                vision_used += 1
                png = page.get_pixmap(dpi=110).tobytes("png")
                scanned = len(text) < MIN_TEXT
                cap = caption(png, "image/png", ctx=text, ocr=scanned)
                if cap:
                    text = cap if scanned else f"{text}\n\n[Figure description, page {n}]\n{cap}"
            if toc:
                for lvl, title in by_page.get(n, ()):
                    cur = _push_heading(stack, lvl, title)
                _append_section(out, cur, text)
            else:
                buf: list[str] = []
                for line in text.splitlines():
                    m = _PDF_NUM_HEADING.match(line)
                    if m:
                        if buf:
                            _append_section(out, cur, "\n".join(buf))
                            buf = []
                        cur = _push_heading(stack, m[1].count(".") + 1, f"{m[1]} {m[2]}")
                    buf.append(line)
                if buf:
                    _append_section(out, cur, "\n".join(buf))
    return out


def _read_pdf(p: Path) -> str:
    return "\n\n".join(t for _, t in _pdf_sections(p))


def _pptx_shapes(shapes, texts: list, imgs: list):
    for sh in shapes:
        if isinstance(sh, GroupShape):
            _pptx_shapes(sh.shapes, texts, imgs)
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


def _read_legacy_doc(p: Path, max_vision_pages: int | None = None) -> list[tuple[str, str]]:
    """Read legacy .doc via antiword, falling back to headless LibreOffice (.doc -> .docx) if needed."""
    if shutil.which("antiword"):
        res = subprocess.run(["antiword", str(p)], capture_output=True, timeout=120,
                             encoding="utf-8", errors="ignore")
        if res.returncode == 0 and res.stdout.strip():
            return markdown_sections(res.stdout)
    if shutil.which("soffice"):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["soffice", "--headless", "--convert-to", "docx", "--outdir", tmp, str(p)],
                           check=True, capture_output=True, timeout=300)
            converted = Path(tmp) / (p.stem + ".docx")
            if converted.exists():
                return _docx_sections(converted, max_vision_pages=max_vision_pages)
    if not shutil.which("antiword") and not shutil.which("soffice"):
        raise RuntimeError("antiword or LibreOffice not installed (sudo apt-get install antiword)")
    return []


def read_sections(p: Path, max_vision_pages: int | None = None) -> list[tuple[str, str]]:
    """Extract [(section_breadcrumb, text)] from any supported document with zero LLM calls."""
    s = p.suffix.lower()
    if s == ".pdf":
        return _pdf_sections(p, max_vision_pages=max_vision_pages)
    if s == ".docx":
        return _docx_sections(p, max_vision_pages=max_vision_pages)
    if s in (".pptx", ".ppt"):
        if s == ".ppt":
            if not shutil.which("soffice"):
                raise RuntimeError("LibreOffice not installed (sudo apt-get install libreoffice-impress)")
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(["soffice", "--headless", "--convert-to", "pptx", "--outdir", tmp, str(p)],
                               check=True, capture_output=True, timeout=300)
                return read_sections(Path(tmp) / (p.stem + ".pptx"), max_vision_pages=max_vision_pages)
        return _pptx_sections(p, max_vision_pages=max_vision_pages)
    if s == ".doc":
        return _read_legacy_doc(p, max_vision_pages=max_vision_pages)
    return markdown_sections(read_file(p))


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
