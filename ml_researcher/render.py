"""Make LLM markdown and researcher source status rows render safely in Streamlit."""
import html
import re

_CODE = re.compile(r"(```.*?```|`[^`\n]+`)", re.S)     # never touch code
_MATH = re.compile(
    r"\$\$(?P<d1>.+?)\$\$"                              # $$ display $$
    r"|\\\[(?P<d2>.+?)\\\]"                             # \[ display \]
    r"|(?P<env>\\begin\{(?P<name>equation|align|gather|multline)\*?\}.*?\\end\{(?P=name)\*?\})"  # bare environment
    r"|\\\((?P<i1>[^\n]+?)\\\)"                         # \( inline \)
    # $inline$ (pandoc rules): opening $ followed by non-space, closing $ preceded by
    # non-space and not followed by a digit -> "$5 and $10" stays text. It may wrap onto the next line, but
    # never across a blank line (a new paragraph).
    r"|(?<![\\$\w])\$(?=[^\s$])(?P<i2>(?:\\.|[^$\\\n]|\n(?![ \t]*\n))+?)(?<=[^\s\\])\$(?!\d)",
    re.S)


def _display(body: str) -> str:
    return f"\n\n$$\n{body.strip()}\n$$\n\n"


def _inline(body: str) -> str:
    body = re.sub(r"\s*\n\s*", " ", body.strip())                       # a wrapped $..$ becomes one line
    body = body.replace(r"\|", r"\Vert ").replace("|", r"\vert ")        # "|" would split table cells
    return f"${body}$"


def _escape(text: str) -> str:
    return re.sub(r"(?<!\\)([$~])", r"\\\1", text)     # stray $ (currency) and ~ (strikethrough)


def _fix_prose(text: str) -> str:
    out, last = [], 0
    for m in _MATH.finditer(text):
        out.append(_escape(text[last:m.start()]))
        if m["d1"] is not None or m["d2"] is not None:
            out.append(_display(m["d1"] if m["d1"] is not None else m["d2"]))
        elif m["env"] is not None:
            out.append(_display(m["env"]))
        else:
            out.append(_inline(m["i1"] if m["i1"] is not None else m["i2"]))
        last = m.end()
    out.append(_escape(text[last:]))
    s = "".join(out)
    return re.sub(r"[ \t]+(\n\n\$\$\n)|(\n\$\$\n\n)[ \t]+", lambda m: m[1] or m[2], s)  # spaces around blocks


def no_images(text: str) -> str:
    """Break Markdown image syntax. A browser loads an image without a click, so text from a page, file or model
    could send data out in its address. Any st.* text or label holding such text goes through here."""
    return str(text).replace("![", "! [")


def to_streamlit_md(md: str, images: bool = False) -> str:
    """Normalise \\( \\) / \\[ \\] / bare environments to $ / $$, keep currency and ~ literal. Images never render
    unless images=True (only for the PDF export, which embeds nothing but the app's own illustrations)."""
    parts = _CODE.split(md)
    fixed = "".join(p if i % 2 else _fix_prose(p) for i, p in enumerate(parts))
    fixed = re.sub(r"\n{3,}", "\n\n", fixed).strip()
    return fixed if images else no_images(fixed)


_PLAIN_MD = re.compile(r"([\\\[\]()!*_`~$#|])")


def plain(text: str) -> str:
    """Escape HTML and Markdown syntax (links, images, formatting, math, autolinks) so untrusted
    feed/model text renders literally in Streamlit without ever executing HTML or creating links."""
    s = html.escape(str(text or ""), quote=False)
    s = _PLAIN_MD.sub(r"\\\1", s)
    s = s.replace("://", r"\://")
    return re.sub(r"(?i)\b(www)\.", r"\1\\.", s)       # GFM also autolinks a bare www.example.com


FOUND_SOURCES_CSS = """
<style>
.mlr-found {
  display: flex;
  align-items: baseline;
  gap: 0.4rem;
  padding-left: 0.85rem;
  font-size: 0.92rem;
  line-height: 1.55;
}
.mlr-found-arrow {
  opacity: 0.75;
  user-select: none;
  flex-shrink: 0;
}
.mlr-found-body {
  min-width: 0;
  overflow-wrap: anywhere;
}
.mlr-found a {
  color: #58a6ff;
  color: light-dark(#0068c9, #58a6ff);
  text-decoration: underline;
  text-underline-offset: 2px;
}
.mlr-found a:hover {
  opacity: 0.85;
}
.mlr-found code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.86em;
  padding: 0.12em 0.38em;
  border-radius: 0.25rem;
  background: rgba(128, 128, 128, 0.16);
  color: #3dd56d;
  color: light-dark(#09ab3b, #3dd56d);
}
.mlr-more {
  display: inline;
}
.mlr-more-btn {
  display: inline-block;
  list-style: none;
  cursor: pointer;
  user-select: none;
  margin-left: 0.3rem;
  padding: 0.05rem 0.48rem;
  border-radius: 999px;
  font-size: 0.82em;
  line-height: 1.4;
  border: 1px solid rgba(128, 128, 128, 0.4);
  background: rgba(128, 128, 128, 0.14);
  vertical-align: baseline;
  transition: background 120ms ease, border-color 120ms ease;
}
.mlr-more-btn::-webkit-details-marker {
  display: none;
}
.mlr-more-btn::marker {
  content: "";
}
.mlr-more-btn:hover {
  background: rgba(128, 128, 128, 0.28);
  border-color: rgba(128, 128, 128, 0.65);
}
.mlr-more-btn:focus-visible {
  outline: 2px solid #58a6ff;
  outline-offset: 2px;
}
.mlr-more[open] .mlr-more-closed,
.mlr-more:not([open]) .mlr-more-open {
  display: none;
}
.mlr-more-list {
  display: block;
  margin-top: 0.3rem;
  padding: 0.2rem 0 0.1rem 0.55rem;
  border-left: 2px solid rgba(128, 128, 128, 0.35);
}
</style>
"""


def short_url(url: str) -> str:
    """arxiv.org/abs/2401.12345 / github.com/a/b / youtube.com/watch?v=x, without the scheme."""
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/")[:60]


def _source_item(kind: str, value: str) -> str:
    text = str(value).strip()
    if kind == "link":
        if text.startswith(("https://", "http://")):
            href = html.escape(text, quote=True)
            label = html.escape(short_url(text), quote=True)
            return f'<a href="{href}" title="{href}" target="_blank" rel="noopener noreferrer">{label}</a>'
        return f"<span>{html.escape(text, quote=True)}</span>"
    return f"<code>{html.escape(text, quote=True)}</code>"


def found_line(node: str, found: dict) -> str:
    """One HTML status row under a finished researcher: up to 4 clickable links / own files inline,
    plus a client-side expandable '+N more' disclosure revealing all remaining sources without a rerun."""
    items = ([_source_item("link", u) for u in found.get("links") or [] if u]
             + [_source_item("file", f) for f in found.get("files") or [] if f])
    if not items:
        return ""
    shown = " &middot; ".join(items[:4])
    if len(items) <= 4:
        return (
            '<div class="mlr-found">'
            '<span class="mlr-found-arrow">&#8627;</span>'
            f'<div class="mlr-found-body">{shown}</div>'
            "</div>"
        )
    extra_count = len(items) - 4
    extra = " &middot; ".join(items[4:])
    return (
        '<div class="mlr-found">'
        '<span class="mlr-found-arrow">&#8627;</span>'
        f'<div class="mlr-found-body">{shown}'
        '<details class="mlr-more">'
        '<summary class="mlr-more-btn" title="Show or hide remaining sources">'
        f'<span class="mlr-more-closed">+{extra_count} more</span>'
        '<span class="mlr-more-open">Show less</span>'
        "</summary>"
        f'<div class="mlr-more-list">{extra}</div>'
        "</details>"
        "</div>"
        "</div>"
    )
