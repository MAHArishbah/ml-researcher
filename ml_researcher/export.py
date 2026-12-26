"""Replies as PDF: markdown -> pandoc -> XeLaTeX, so equations are typeset by real LaTeX.

Needs (once, in WSL):
    sudo apt install pandoc texlive-xetex texlive-latex-extra texlive-fonts-recommended lmodern

The reply goes through render.to_streamlit_md first (\\( \\) and \\[ \\] become $ / $$, a currency $ stays
literal), the same text the chat renders. Safety: raw LaTeX in the reply is NOT passed through (markdown
without raw_tex), pandoc runs with --sandbox (it reads no files and fetches no URLs beyond its own arguments;
remote images become their alt text), and XeLaTeX runs without shell-escape.
If the LaTeX doesn't compile (a model wrote math LaTeX can't parse), it is built again with math left as plain
text; if that fails too, the "PDF" is a one-page note saying why. Clicking download never errors.

    python -m ml_researcher.export          # self-test: writes export_test.pdf
"""
import functools
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict
from datetime import date
from pathlib import Path

from .render import no_images, to_streamlit_md

log = logging.getLogger("ml_researcher.export")

PANDOC = shutil.which("pandoc")
ENGINE = next((e for e in ("xelatex", "lualatex") if shutil.which(e)), None)
AVAILABLE = bool(PANDOC and ENGINE)
INSTALL = "sudo apt install pandoc texlive-xetex texlive-latex-extra texlive-fonts-recommended lmodern"
TIMEOUT = 120                      # s per pandoc run (the first XeLaTeX run builds its font cache: slow)

# long code lines wrap instead of running off the page
HEADER = r"""
\usepackage{fvextra}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,breakanywhere,commandchars=\\\{\}}
"""


def _font(*names: str) -> str | None:
    """First of these fonts that is installed (fc-list), so a machine without it still gets a PDF."""
    if not shutil.which("fc-list"):
        return None
    try:
        have = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return next((n for n in names if n in have), None)


@functools.cache
def _font_vars() -> list:
    out = []
    for var, names in (("mainfont", ("DejaVu Serif", "Noto Serif")), ("sansfont", ("DejaVu Sans", "Noto Sans")),
                       ("monofont", ("DejaVu Sans Mono", "Noto Mono"))):
        if name := _font(*names):
            out += ["-V", f"{var}={name}"]
    return out


# Dangerous TeX control sequences that must never execute inside math mode (file I/O, shell escape,
# catcode/macro redefinition, external image/Lua hooks).
_DANGEROUS_TEX_CMD = re.compile(
    r"\\(?:input|include|openin|openout|read|write|immediate|catcode|csname|endcsname|"
    r"def|edef|gdef|xdef|let|futurelet|expandafter|directlua|latelua|luaexec|"
    r"XeTeX[A-Za-z]*|special|usepackage|RequirePackage|documentclass|includegraphics|"
    r"verbatiminput|lstinputlisting|pdffiledump|pdfobj|pdfximage|scantokens|"
    r"every[a-z]+|outer|global|long|protected|toks|font|batchmode|nonstopmode|"
    r"scrollmode|errorstopmode|newwrite|newread|closein|closeout|shipout|"
    r"message|errmessage|show|tracing[a-z]*)(?![A-Za-z])",
    re.IGNORECASE,
)
_MATH_SPAN = re.compile(r"(\$\$[\s\S]*?\$\$|\$(?!\s)(?:\\.|[^$\\\n])+(?<!\s)\$)")


def _sanitize_math_latex(md: str) -> str:
    """Strip dangerous TeX primitives inside `$...$` / `$$...$$` math spans before Pandoc runs."""
    if "\\" not in md or "$" not in md:
        return md

    def _clean(m: re.Match) -> str:
        return _DANGEROUS_TEX_CMD.sub(lambda cmd: cmd.group(0)[1:], m.group(0))

    return _MATH_SPAN.sub(_clean, md)


def _pandoc(md: str, title: str, out: Path, tmp: Path, math: bool) -> tuple[bool, str]:
    header = tmp / "header.tex"
    header.write_text(HEADER)
    clean_title = re.sub(r"[\r\n\x00-\x1f]+", " ", str(title or "Residual")).strip()[:200] or "Residual"
    reader = "markdown-raw_tex-raw_attribute-yaml_metadata_block-latex_macros" + ("" if math else "-tex_math_dollars")
    cmd = [PANDOC, "-f", reader, "-o", str(out), f"--pdf-engine={ENGINE}",
           "--pdf-engine-opt=-no-shell-escape", "--sandbox",
           "-H", str(header), "-M", f"title={clean_title}", "-M", f"date={date.today():%d %B %Y}",
           "-V", "geometry:margin=2cm", "-V", "fontsize=11pt", "-V", "colorlinks=true",
           "-V", "linkcolor=blue", "-V", "urlcolor=blue", *_font_vars()]
    # Paranoid TeX file-access limits: reads/writes confined to cwd (tmp), shell escape disabled
    tex_env = {**os.environ, "openin_any": "p", "openout_any": "p", "shell_escape": "f"}
    try:
        r = subprocess.run(cmd, input=md, capture_output=True, text=True, timeout=TIMEOUT, cwd=tmp, env=tex_env)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {TIMEOUT} s"
    ok = r.returncode == 0 and out.exists() and out.stat().st_size > 0
    return ok, r.stderr[-1500:]


PDF_CACHE_SIZE = 32
_pdf_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_pdf_cache_lock = threading.Lock()


_MD_IMAGE = re.compile(r"!\[((?:[^\[\]\n]|\[[^\[\]\n]*\])*)\]\(([^)\n]+)\)")
_STAGED_OR_REMOTE_IMG = re.compile(
    r"^!\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\]\((?:gen_\d+\.png|https?://[^)\s]+)\)$"
)


def _extract_img_target(raw_dest: str) -> str:
    """Extract the destination path/URL from an inline Markdown image `(dest "optional title")`."""
    s = raw_dest.strip()
    if s.startswith("<") and ">" in s:
        return s[1:s.index(">")].strip()
    return s.split(None, 1)[0] if s else ""


def _stage_generated_images(md: str, tmp: Path) -> str:
    """Copy ONLY local image references that pass `imagegen._in_generated()` into `tmp` so pandoc `--sandbox`
    embeds them safely. Arbitrary local paths (including titled inline images, reference-style images, and
    symlinks/outside paths) are turned into plain alt text; remote http(s) images stay remote so pandoc
    `--sandbox` turns them into alt text as before."""
    if "![" not in md:
        return md
    from .imagegen import _in_generated
    idx = 0
    kept_tokens: dict[str, str] = {}

    def repl(m: re.Match) -> str:
        nonlocal idx
        alt = m.group(1)
        target = _extract_img_target(m.group(2))
        low = target.lower()
        if low.startswith(("http://", "https://")) and not any(ch in target for ch in " \t\r\n"):
            token = f"MLRIMGKEEPTOKEN{len(kept_tokens)}END"
            kept_tokens[token] = f"![{alt}]({target})"
            return token                         # pandoc --sandbox refuses remote fetch -> alt text
        if low.startswith(("data:", "javascript:", "file:")):
            return alt
        valid = _in_generated(target)
        if valid is None:
            return alt                           # outside GENERATED_DIR / symlink / .. -> never passed to XeLaTeX
        staged = tmp / f"gen_{idx}.png"
        idx += 1
        shutil.copyfile(valid, staged)
        token = f"MLRIMGKEEPTOKEN{len(kept_tokens)}END"
        kept_tokens[token] = f"![{alt}]({staged.name})"
        return token

    out = _MD_IMAGE.sub(repl, md)
    # Any remaining `![` (reference-style images `![alt][id]`, shortcut refs, malformed inline syntax) is
    # neutralized so Pandoc can never emit `\includegraphics` for an unverified path.
    out = no_images(out)
    for token, replacement in kept_tokens.items():
        out = out.replace(token, replacement)
    return out


def _render_pdf(markdown: str, title: str) -> tuple[bytes, bool]:
    """(PDF bytes, rendered_ok). Never raises: see the module docstring for the fallbacks."""
    if not AVAILABLE:
        return _note_pdf(f"PDF export needs pandoc and XeLaTeX. Install them in WSL with: {INSTALL}"), False
    md = to_streamlit_md(markdown, images=True)
    with tempfile.TemporaryDirectory(prefix="mlr-pdf-") as d:
        tmp = Path(d)
        md = _stage_generated_images(md, tmp)
        md_math = _sanitize_math_latex(md)
        out = tmp / "reply.pdf"
        ok, err = _pandoc(md_math, title, out, tmp, math=True)
        if not ok:
            log.warning("pdf export failed, retrying without math: %s", err[-300:], extra={"json_fields": {
                "event": "pdf_export_error", "stage": "math", "error": err[-1000:]}})
            ok, err = _pandoc(md, title, out, tmp, math=False)
        if ok:
            return out.read_bytes(), True
    log.error("pdf export failed: %s", err[-300:], extra={"json_fields": {
        "event": "pdf_export_error", "stage": "plain", "error": err[-1000:]}})
    return _note_pdf("Sorry, this reply could not be turned into a PDF. Use Copy for the text; "
                     "the app log has the error (event pdf_export_error)."), False


def to_pdf(markdown: str, title: str = "Residual") -> bytes:
    """PDF bytes for one reply. Never raises. Successful renders are cached (last PDF_CACHE_SIZE); a failure note
    is NOT, so a transient problem (e.g. a first-run XeLaTeX font-cache timeout) is retried on the next click."""
    key = (markdown, title)
    with _pdf_cache_lock:
        if key in _pdf_cache:
            _pdf_cache.move_to_end(key)
            return _pdf_cache[key]
    data, ok = _render_pdf(markdown, title)
    if ok:
        with _pdf_cache_lock:
            _pdf_cache[key] = data
            while len(_pdf_cache) > PDF_CACHE_SIZE:
                _pdf_cache.popitem(last=False)
    return data


def _uncached_pdf(markdown: str, title: str = "Residual") -> bytes:
    return _render_pdf(markdown, title)[0]


to_pdf.__wrapped__ = _uncached_pdf          # same name the earlier lru_cache version exposed (used by tests)


def _note_pdf(text: str) -> bytes:
    """A minimal one-page PDF showing `text` (no dependencies), so a failed export still downloads a readable
    file instead of a broken one."""
    lines = []
    for para in text.split("\n"):
        while len(para) > 90:
            cut = para.rfind(" ", 0, 90)
            cut = cut if cut > 0 else 90
            lines.append(para[:cut])
            para = para[cut:].lstrip()
        lines.append(para)
    esc = [re.sub(r"([\\()])", r"\\\1", ln.encode("latin-1", "replace").decode("latin-1")) for ln in lines]
    stream = "BT /F1 11 Tf 56 780 Td 14 TL " + " ".join(f"({ln}) '" for ln in esc) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    pdf, offsets = "%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(pdf.encode("latin-1")))
        pdf += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(pdf.encode("latin-1"))
    pdf += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    pdf += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return pdf.encode("latin-1")


def _safe(thread: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", thread).strip("-") or "conversation"


def file_name(thread: str, n: int | None = None) -> str:
    """Safe download name: <conversation>-reply-<n>.pdf, or <conversation>.pdf for the whole conversation."""
    return f"{_safe(thread)}-reply-{n}.pdf" if n is not None else f"{_safe(thread)}.pdf"


def reply_markdown(text: str, generated_images: list | None = None) -> str:
    """Reply text plus safe local image embeds for verified `_in_generated` illustrations."""
    if not generated_images:
        return text
    from .imagegen import GENERATED_CAPTION, _in_generated
    embeds = [
        f"![{GENERATED_CAPTION}]({valid})"
        for raw_p in generated_images
        if (valid := _in_generated(raw_p)) is not None
    ]
    return f"{text}\n\n" + "\n\n".join(embeds) if embeds else text


def conversation_markdown(messages: list) -> str:
    """A whole conversation as one markdown document: each question (typed text; attached images are noted, with
    what the model read from them) and each reply under its own heading. Headings inside replies are pushed down
    two levels so they sit under the reply's heading."""
    from langchain_core.messages import HumanMessage

    from .llm import text_of
    parts, q, r = [], 0, 0
    for m in messages:
        text = text_of(m)
        if isinstance(m, HumanMessage):
            q += 1
            extra = getattr(m, "additional_kwargs", None) or {}
            typed = extra.get("typed")
            body = text if typed is None else typed
            imgs, docs = extra.get("images") or [], extra.get("files") or []
            if docs:
                names = ", ".join(f.get("name", "document") if isinstance(f, dict) else Path(str(f)).name for f in docs)
                body += f"\n\n*({len(docs)} file{'s' if len(docs) > 1 else ''} attached: {names})*"
            if imgs:
                n = len(imgs)
                rest = text[len(typed or ""):].strip()
                if docs:
                    rest = "\n\n".join(re.findall(r"<attached_image\b[\s\S]*?</attached_image>", rest))
                body += (f"\n\n*({n} image{'s' if n > 1 else ''} attached; what the model read from "
                         f"{'them' if n > 1 else 'it'}:)*\n\n" + rest)
            parts.append(f"# Question {q}\n\n{body}")
        else:
            r += 1
            extra = getattr(m, "additional_kwargs", None) or {}
            body = re.sub(r"^(#{1,4}) ", lambda h: "#" * min(len(h[1]) + 2, 6) + " ", text, flags=re.M)
            body = reply_markdown(body, extra.get("generated_images"))
            parts.append(f"# Reply {r}\n\n{body}")
    return "\n\n".join(parts)


SAMPLE = r"""## Fisher information

The Fisher information is $F(\theta) = \mathbb{E}\left[\nabla_\theta \log p(x\mid\theta)\,
\nabla_\theta \log p(x\mid\theta)^\top\right]$, and with \(\theta \in \mathbb{R}^d\):

\[ \tilde\nabla L = F^{-1} \nabla L \]

| Method | Cost | Note |
|---|---|---|
| SGD | $O(d)$ | costs \$0 |
| Natural gradient | $O(d^3)$ | uses $F^{-1}$ |

```python
def natural_gradient(grad, fisher, damping=1e-3):  # a deliberately long line to check that code wraps instead of running off the page
    return np.linalg.solve(fisher + damping * np.eye(len(grad)), grad)
```

Greek in prose: θ, λ, ∇ — and a link: [Amari 1998](https://doi.org/10.1162/089976698300017746).
"""

if __name__ == "__main__":
    print("pandoc:", PANDOC, "| engine:", ENGINE, "| fonts:", _font_vars())
    data = to_pdf(SAMPLE, "Export self-test")
    Path("export_test.pdf").write_bytes(data)
    print(f"export_test.pdf: {len(data):,} bytes ({'typeset' if len(data) > 5000 else 'fallback note'})")
