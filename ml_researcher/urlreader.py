"""URL opener for /read questions: fetch ONE page the user typed, as plain text, behind strict guardrails.

    /read https://example.com/post  what does it say about superposition?

Guardrails:
  - only the URL the user typed (the model can never ask for a fetch, links on the page are never followed);
  - https only; the host (and every redirect hop, at most MAX_REDIRECTS) must resolve to public internet
    addresses: localhost, private, link-local and reserved ranges are refused (no access to this machine
    or the local network). The connection is made to the exact address that was checked (pinned), so a
    DNS answer that changes between check and connect (DNS rebinding) can't redirect it; TLS still
    verifies the certificate for the real hostname;
  - web pages (up to 10 MB) and PDFs (up to 15 MB) only; per-read timeouts AND a total deadline, so a
    server that drips bytes can't hold the turn open;
  - only text is kept (scripts, styles, navigation, forms dropped), capped at MAX_CHARS (then condensed to ~5k
    tokens in graph.py); the caller treats it as untrusted data (wrapped, scanned for injection phrases).
"""
import contextlib
import ipaddress
import logging
import re
import socket
import time
from urllib.parse import urljoin, urlparse

import certifi
import lxml.etree
import lxml.html
import urllib3

from . import readers

log = logging.getLogger("ml_researcher.urlreader")
READ_CMD = re.compile(r"(?<!\S)/read(?!\S)", re.IGNORECASE)   # the /read command, anywhere in the message
URL = re.compile(r"https?://[^\s<>\"']+")
_ARXIV_ABS = re.compile(
    r"^https://(?:www\.)?arxiv\.org/abs/((?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?)/?$",
    re.IGNORECASE,
)
MAX_BYTES = {"html": 10_000_000, "pdf": 35_000_000}    # pages embed images/scripts; only text is kept
MAX_CHARS = 200_000                      # read long articles whole; graph.py condenses them to ~5k tokens
MAX_REDIRECTS = 3
TIMEOUT = urllib3.Timeout(connect=10, read=20)   # per connect / per read (s)
TOTAL_SECONDS = 60                       # whole download, however slowly bytes arrive
HEADERS = {"User-Agent": "residual/1.0 (personal study assistant; reads one page on request)"}
HTML_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
DROP = "//script|//style|//noscript|//svg|//nav|//footer|//form|//iframe|//button|//aside"
BLOCKS = ("h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "figcaption", "td")


class ReadError(Exception):
    """The page can't be read safely; the message says why (shown to the model and logged)."""


def parse_read(message: str) -> tuple[str, str] | None:
    """A message containing the /read command and a link, in any order -> (url, question), else None.
    Still opt-in: a link without /read is never fetched. With several links, the first one is read."""
    message = message or ""
    url = URL.search(message)
    if not READ_CMD.search(message) or not url:
        return None
    question = URL.sub(" ", READ_CMD.sub(" ", message), count=1)
    return url[0].rstrip(").,;"), re.sub(r"\s+", " ", question).strip()


def _check_host(url: str) -> str:
    """https + every address the host resolves to must be public. Returns the address to connect to."""
    parts = urlparse(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ReadError("only https:// links are allowed")
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ReadError(f"cannot resolve {parts.hostname}") from None
    ips = [ipaddress.ip_address(info[4][0]) for info in infos]
    for ip in ips:
        if not ip.is_global or ip.is_multicast:
            raise ReadError(f"{parts.hostname} points to a non-public address ({ip}); refused")
    return str(sorted(ips, key=lambda ip: ip.version)[0])          # prefer IPv4


def _get(url: str, ip: str, headers: dict | None = None):
    """GET pinned to the checked address: TCP goes to `ip`, while SNI, the Host header and certificate
    verification use the URL's hostname. No new DNS lookup happens, so DNS rebinding can't swap the target."""
    parts = urlparse(url)
    pool = urllib3.HTTPSConnectionPool(ip, port=parts.port or 443, server_hostname=parts.hostname,
                                       assert_hostname=parts.hostname, cert_reqs="CERT_REQUIRED",
                                       ca_certs=certifi.where(), timeout=TIMEOUT, retries=False)
    path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    req_headers = {**(headers if headers is not None else HEADERS), "Host": parts.netloc}
    try:
        r = pool.urlopen("GET", path, headers=req_headers, redirect=False,
                         preload_content=False)
    except BaseException:
        pool.close()
        raise
    with contextlib.suppress(AttributeError):
        r._mlr_pool = pool                  # one pool per pinned request: _close() shuts it with the response
    return r


_DEFAULT_GET = _get


def _close(r) -> None:
    """Release a _get() response AND close its one-off connection pool, so no socket waits for garbage collection."""
    with contextlib.suppress(Exception):
        r.release_conn()
    pool = getattr(r, "_mlr_pool", None)
    if pool is not None:
        with contextlib.suppress(Exception):
            pool.close()


XML_TYPES = ("text/xml", "application/xml")   # YouTube caption tracks; only when a caller opts in
FEED_TYPES = ("application/rss+xml", "application/atom+xml", "application/xml", "text/xml")
JSON_TYPES = ("application/json",)


def _host_allowed(url: str, allowed_hosts) -> bool:
    """True when `url` is https:// and its hostname matches an entry in `allowed_hosts` (exact or subdomain).
    A backslash or a user@ part is refused: browsers read https://evil.com\\@good.com/ as host evil.com while
    urlparse says good.com, so such a link could pass this check and still open another site."""
    if "\\" in (url or ""):
        return False
    parts = urlparse(url or "")
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme != "https" or not host or "@" in parts.netloc:
        return False
    for entry in allowed_hosts:
        dom = str(entry or "").lower().lstrip(".").rstrip(".")
        if dom and (host == dom or host.endswith("." + dom)):
            return True
    return False


def _download(
    url: str,
    extra_types: tuple = (),
    allowed_hosts: set | frozenset | tuple | None = None,
    max_bytes: int | None = None,
    headers: dict | None = None,
    only_extra_types: bool = False,
) -> tuple[str, bytes, str]:
    """(final url, body, content type) following at most MAX_REDIRECTS hops, each one re-checked and pinned.
    Accepts HTML/plain text and PDF; `extra_types` (e.g. XML_TYPES, FEED_TYPES, JSON_TYPES) are allowed too
    (or exclusively when `only_extra_types=True`). When `allowed_hosts` is set, every hop (initial URL and
    every redirect target) must be https on an allowed host or subdomain. `max_bytes` overrides the default
    HTML/PDF size cap."""
    deadline = time.monotonic() + TOTAL_SECONDS
    for _ in range(MAX_REDIRECTS + 1):
        if allowed_hosts is not None and not _host_allowed(url, allowed_hosts):
            host = (urlparse(url).hostname or "").lower() or "unknown"
            raise ReadError(f"host {host} is not allowed")
        try:
            ip = _check_host(url)
            if headers is None:
                r = _get(url, ip)
            else:
                try:
                    r = _get(url, ip, headers=headers)
                except TypeError:
                    if _get is _DEFAULT_GET:
                        raise
                    r = _get(url, ip)
        except urllib3.exceptions.HTTPError as e:
            raise ReadError(f"connection failed: {type(e).__name__}") from None
        try:
            if r.status in (301, 302, 303, 307, 308):
                location = (r.headers.get("Location") or "").strip()
                if not location:                 # urljoin(url, "") is url itself: fail now, don't loop
                    raise ReadError(f"HTTP {r.status} redirect without a Location header")
                url = urljoin(url, location)
                continue
            if r.status != 200:
                raise ReadError(f"HTTP {r.status}")
            ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if only_extra_types:
                if ctype not in extra_types:
                    raise ReadError(f"unsupported content type {ctype or 'unknown'}")
            elif ctype not in HTML_TYPES and ctype != "application/pdf" and ctype not in extra_types:
                raise ReadError(f"unsupported content type {ctype or 'unknown'}")
            limit = max_bytes if max_bytes is not None else MAX_BYTES["pdf" if ctype == "application/pdf" else "html"]
            limit_label = f"{limit // 1_000_000} MB" if limit >= 1_000_000 else f"{limit} bytes"
            try:
                declared = int(r.headers.get("Content-Length") or 0)
            except ValueError:                   # malformed header: rely on the streamed size check below
                declared = 0
            if declared > limit:                 # refuse before downloading
                raise ReadError(f"larger than {limit_label}")
            body = bytearray()
            try:
                for part in r.stream(64_000):
                    body += part
                    if len(body) > limit:
                        raise ReadError(f"larger than {limit_label}")
                    if time.monotonic() > deadline:
                        raise ReadError(f"download took longer than {TOTAL_SECONDS} s")
            except urllib3.exceptions.HTTPError as e:
                raise ReadError(f"download failed: {type(e).__name__}") from None
            return url, bytes(body), ctype
        finally:
            _close(r)
    raise ReadError(f"more than {MAX_REDIRECTS} redirects")


def _html_text(body: bytes) -> tuple[str, str]:
    try:
        doc = lxml.html.fromstring(body)
    except (lxml.etree.ParserError, ValueError) as e:   # empty or unparseable page
        raise ReadError(f"unreadable HTML page ({type(e).__name__})") from None
    for el in doc.xpath(DROP):
        el.drop_tree()
    # Preserve LaTeX equations in arXiv / LaTeXML HTML (<math alttext="...">) instead of flattened MathML glyphs
    for math_el in doc.xpath("//math[@alttext]"):
        alt = (math_el.get("alttext") or "").strip()
        if alt:
            tail = math_el.tail or ""
            parent = math_el.getparent()
            span = lxml.html.Element("span")
            span.text = f" ${alt}$ "
            span.tail = tail
            if parent is not None:
                parent.replace(math_el, span)
    title = (doc.findtext(".//title") or "").strip()
    # outermost blocks only: a <p> inside an <li> or <td> is already part of that block's text
    blocks = [re.sub(r"\s+", " ", el.text_content()).strip() for el in doc.iter(*BLOCKS)
              if not any(a.tag in BLOCKS for a in el.iterancestors())]
    text = "\n\n".join(b for b in blocks if len(b) > 1)
    if len(text) < 200:                          # unusual markup: fall back to all visible text
        text = re.sub(r"\n\s*\n+", "\n\n", doc.text_content())
    return title, text


def _pdf_text(body: bytes) -> tuple[str, str]:
    title, sections = readers.pdf_bytes_sections(body, max_vision_pages=0)
    parts = []
    for sec, chunk in sections:
        chunk = chunk.strip()
        if not chunk:
            continue
        parts.append(f"[Section: {sec}]\n{chunk}" if sec and sec not in chunk[:200] else chunk)
    return title, "\n\n".join(parts)


def _accepts_kw(fn, name: str) -> bool:
    import inspect
    params = inspect.signature(fn).parameters
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_download(url: str, *, allowed_hosts=None, **kw):
    if allowed_hosts is not None and _accepts_kw(_download, "allowed_hosts"):
        kw["allowed_hosts"] = allowed_hosts
    return _download(url, **kw)


def read(url: str, *, allowed_hosts: set | list | tuple | frozenset | None = None) -> dict:
    """{'url', 'title', 'text', 'chars', 'truncated'}; raises ReadError when the page can't be read safely.
    For canonical https://arxiv.org/abs/<id> links, automatically reads the full paper via arxiv.org/html/<id>
    with fallback to arxiv.org/pdf/<id>.pdf (strictly pinned to arxiv.org on every hop)."""
    m = _ARXIV_ABS.match((url or "").strip())
    if m:
        arxiv_id = m[1]
        arxiv_hosts = {"arxiv.org"} if allowed_hosts is None else set(allowed_hosts)
        try:
            final, body, ctype = _call_download(f"https://arxiv.org/html/{arxiv_id}", allowed_hosts=arxiv_hosts)
        except ReadError:
            final, body, ctype = _call_download(f"https://arxiv.org/pdf/{arxiv_id}.pdf", allowed_hosts=arxiv_hosts)
    else:
        final, body, ctype = _call_download(url, allowed_hosts=allowed_hosts)
    title, text = _pdf_text(body) if ctype == "application/pdf" else _html_text(body)
    text = text.strip()
    if not text:
        raise ReadError("no readable text on the page")
    canonical = f"https://arxiv.org/abs/{m[1]}" if m else final
    page = {"url": canonical, "title": title[:200], "text": text[:MAX_CHARS], "chars": len(text),
            "truncated": len(text) > MAX_CHARS}
    log.info("read %s (%d chars)", final, len(text), extra={"json_fields": {
        "event": "url_read", "url": url, "final_url": final, "bytes": len(body), "chars": len(text),
        "content_type": ctype}})
    return page
