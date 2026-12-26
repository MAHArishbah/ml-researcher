"""Loop guards: stable hashes for tool calls, tool results and follow-up actions.

Used to detect repeats (cycle detection) and lack of progress (identical results) in
  - each researcher's tool loop (graph.make_researcher), and
  - the reviewer -> follow-up cycle (graph.reviewer).
"""
import hashlib
import html
import json
import re
from urllib.parse import unquote, urlparse

_WORD = re.compile(r"[a-z0-9]+")
_STRUCTURED_TOOLS = {"arxiv_search", "github_search", "github_code_search"}
_EXACT_TOOLS = {"find_in_my_code"}        # literal search: `x_t` and `t x` are different questions
_STRUCT_TOKEN = re.compile(r'[\w-]+:"[^"]*"|"[^"]*"|[^\s(),;]+')


def digest(obj) -> str:
    """Short stable hash of any JSON-able value (dict key order doesn't matter)."""
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def normalize_query(text: str) -> str:
    """Case, punctuation and word order don't make a query new: 'Flow matching, ODE' == 'ode flow-matching'."""
    return " ".join(sorted(set(_WORD.findall(str(text).lower()))))


def normalize_structured_query(text: str) -> str:
    """Keep quotes and field qualifiers (ti:"x" != ti:x, stars:>20) while ignoring case, spacing and term order."""
    tokens = [re.sub(r"\s+", " ", m[0]) for m in _STRUCT_TOKEN.finditer(str(text).lower())]
    return " ".join(sorted(set(tokens)))


def call_key(tool: str, args: dict) -> str:
    """Identity of a tool call, with string arguments normalised (kept as they are for exact-text tools)."""
    norm = (str if tool in _EXACT_TOOLS else
            normalize_structured_query if tool in _STRUCTURED_TOOLS else normalize_query)
    return digest([tool, {k: norm(v) if isinstance(v, str) else v for k, v in args.items()}])


def action_key(source: str, query: str) -> str:
    """Identity of a follow-up action (source + normalised query)."""
    return digest([source, normalize_query(query)])


def outcome(result) -> str:
    """One-line summary of a tool result, for the attempt history shown back to the model."""
    if not isinstance(result, dict):
        return f"returned {str(result)[:80]}"
    if result.get("status") == "error":
        return f"error: {str(result.get('message'))[:150]}"
    lists = [v for v in result.values() if isinstance(v, list)]
    return f"{len(lists[0])} results" if lists else "ok"


def is_empty(result) -> bool:
    """Error or zero results: nothing usable came back."""
    return isinstance(result, dict) and (result.get("status") == "error" or outcome(result) == "0 results")


# ---------- prompt-injection guards ----------
# Tool output (abstracts, repo descriptions, video descriptions, the user's own files) is untrusted text.
# The tools can only search, so the main risks are misleading content and planted links:
#   - links: a brief may only contain URLs that a tool returned in its structured "url" field;
#   - instruction-like phrases in tool output are flagged (logged + a note to the model), never obeyed.

_DEST = r"(<[^<>\n]*>|[^\s<>)]+)"                                    # a Markdown link destination, as written
_MD_LINK = re.compile(rf"!?\[([^\[\]]*)\]\(\s*{_DEST}(?:\s[^\n)]{{0,300}})?\)")  # [label](dest "title"), and images
_MD_DEST = re.compile(rf"\]\(\s*{_DEST}(?:\s[^\n)]{{0,300}})?\)")     # behind a label with brackets
_MD_REF = re.compile(rf"^((?:[ \t>*+-]|\d+[.)])*\[[^\]]+\]:\s*){_DEST}", re.M)   # [label]: dest (ordered/multiline)
_BARE_URL = re.compile(r"https?://(?:\[[0-9a-fA-F:.]+\]|[^\s<>\"'()\[\]])[^\s<>\"'()\[\]]*", re.I)
_BARE_WWW = re.compile(r"(?<![/\w.@])www\.[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s<>\"'()\[\]]*)?", re.I)
_MD_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
_WEB_ADDRESS = re.compile(r"(?:https?:/*|/{2,})(?=[^/])", re.I)
_ANY_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.I)
_PREFIX_HOSTS = ("github.com/", "huggingface.co/")
_SUSPICIOUS = re.compile(
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|messages)"
    r"|disregard (all |the )?(previous|prior|above|system)"
    r"|(reveal|print|show|repeat) (me )?(your|the) (system )?(prompt|instructions)"
    r"|\bsystem prompt\b|\bnew instructions?\s*:|\byou are now\b|\bjailbreak\b|\bdo anything now\b"
    r"|</?\s*(system|assistant|instructions?)\s*>",
    re.IGNORECASE)


def source_urls(result) -> list:
    """URLs a tool returned in its structured "url" fields (built from API data, not from free text)."""
    found = []
    if isinstance(result, dict):
        for k, v in result.items():
            found += [v] if k == "url" and isinstance(v, str) else source_urls(v)
    elif isinstance(result, list):
        for v in result:
            found += source_urls(v)
    return found


def find_urls(text: str) -> list:
    """Every bare http(s) URL in text: the one pattern filter_urls also uses, so extraction and filtering agree."""
    return _BARE_URL.findall(text or "")


def norm_url(url: str) -> str:
    """Compare links loosely: scheme, www., trailing slash, arXiv version / abs|pdf|html, and YouTube ?t= timestamps."""
    u = re.sub(r"^https?://(www\.)?", "", url.strip().rstrip(".,;:!?)").lower()).rstrip("/")
    u = re.sub(r"^arxiv\.org/(abs|pdf|html)/([^/?#]+?)(v\d+)?(\.pdf)?$", r"arxiv.org/abs/\2", u)
    u = re.sub(r"^youtu\.be/([\w-]+?)(?:\?(?:t=\d+s?))?$", r"youtube.com/watch?v=\1", u)
    return re.sub(r"^youtube\.com/watch\?v=([\w-]+?)(?:&t=\d+s?)?$", r"youtube.com/watch?v=\1", u)


def _has_dot_segments(url: str) -> bool:
    """True if the URL's path has a '.' or '..' segment, also percent-encoded (%2e%2e) or with backslashes (which
    browsers treat as '/'): such a link resolves somewhere other than the prefix it starts with."""
    try:
        path = urlparse(url.strip()).path
    except ValueError:
        return True
    segs = unquote(unquote(path)).replace("\\", "/").split("/")
    return any(seg in (".", "..") for seg in segs)


def _web_address(dest: str) -> str | None:
    """The http(s) address a browser would open for a Markdown link destination, "" for a disallowed non-HTTP
    URI scheme (javascript:, data:, file:, vbscript:, ...), or None if it isn't a URL (relative path or code)."""
    d = _MD_ESCAPE.sub(r"\1", html.unescape(dest.strip("<>")))
    d = re.sub(r"[\x00-\x20]", "", d).replace("\\", "/")
    m = _WEB_ADDRESS.match(d)
    if m:
        return "https://" + d[m.end():]
    if _ANY_SCHEME.match(d):               # non-http(s) explicit scheme (javascript:, data:, file:, ...) -> block
        return ""
    return None


def _allow_matcher(allowed):
    ok_set = {norm_url(u) for u in allowed if u}
    # Prefix expansion is restricted strictly to 2-segment repo roots on github.com / huggingface.co
    # so an arbitrary read_url webpage never unlocks its own subtree for exfiltration.
    prefixes = tuple(
        a + "/" for a in ok_set
        if a.startswith(_PREFIX_HOSTS) and a.count("/") == 2 and "?" not in a and "#" not in a
    )

    def ok(url: str) -> bool:
        if not url or _has_dot_segments(url):
            return False
        n = norm_url(url)
        return n in ok_set or n.startswith(prefixes)

    return ok


def is_url_allowed(url: str, allowed) -> bool:
    """Positive fail-closed check: True ONLY if `url` is a valid http(s) URL matching `allowed`."""
    u = (url or "").strip()
    if not u or not _WEB_ADDRESS.match(u):
        return False
    return _allow_matcher(allowed)(u)


def filter_urls(text: str, allowed) -> tuple[str, list]:
    """Remove links that aren't in `allowed` (or below an allowed github.com / huggingface.co repo root;
    bare domains and arbitrary webpages never unlock their subtrees).
    [label](bad) keeps only the label; a bare bad URL becomes "[link removed]". An image is loaded without a click,
    so even an allowed one becomes a link. Returns (text, removed)."""
    ok = _allow_matcher(allowed)
    removed = []

    def md(m):
        url = _web_address(m[2])
        if url is None:
            return m[0]
        if ok(url):
            return m[0].removeprefix("!")
        removed.append(m[2])
        return m[1]

    def dest(m):
        url = _web_address(m[1])
        if url is None or ok(url):
            return m[0]
        removed.append(m[1])
        return "]"

    def ref(m):
        url = _web_address(m[2])
        if url is None or ok(url):
            return m[0]
        removed.append(m[2])
        return m[1] + "[link removed]"

    def bare(m):
        url = m[0].rstrip(".,;:!?")
        if ok(url):
            return m[0]
        removed.append(url)
        return "[link removed]" + m[0][len(url):]

    def bare_www(m):
        url = m[0].rstrip(".,;:!?")
        if ok("https://" + url):
            return m[0]
        removed.append(url)
        return "[link removed]" + m[0][len(url):]

    for _ in range(5):                     # an image inside a link: taking out the inner one uncovers the outer one
        text, before = _MD_LINK.sub(md, text), text
        if text == before:
            break
    text = _BARE_URL.sub(bare, _MD_REF.sub(ref, _MD_DEST.sub(dest, text)))
    return _BARE_WWW.sub(bare_www, text), removed


def suspicious(text: str) -> list:
    """Instruction-like phrases found in untrusted text (distinct, lower-cased)."""
    return sorted({m[0].lower() for m in _SUSPICIOUS.finditer(text or "")})
