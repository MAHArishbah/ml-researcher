"""Index of the user's own code: a second Chroma collection (ml_code_<model>_<dim>) beside the notes.

    python -m ml_researcher.ingest --code                 # CODE_DIRS from .env (default /mnt/e/AI_ML/Prac)

Chunking follows code structure, so a search hit is a whole unit with its location:
  .py      module header (imports, docstring, top-level code), each function, each class (or each method
           of a large class), via the ast module; very long bodies split by lines
  .ipynb   consecutive cells packed together; code + markdown; outputs trimmed, images dropped
  others   (.js .ts .md .yaml .sh ...) blocks between blank lines, packed
Every chunk starts with "# <relative path> :: <symbol> (line N)".

Secrets never leave the machine: secret-looking files are skipped, and before a chunk is embedded or stored,
anything that looks like an API key, token, private key or password assignment is replaced by <redacted>.
"""
import ast
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import CODE_DIRS, CODE_SKIP_DIRS
from .store_chroma import ChromaIndex

log = logging.getLogger("ml_researcher.codeindex")
CODE_EXTS = {".py", ".ipynb", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp", ".go", ".rs",
             ".sh", ".sql", ".r", ".scala", ".kt", ".yaml", ".yml", ".toml", ".md"}
SKIP_DIRS = {"venv", "env", ".venv", "site-packages", "node_modules", "__pycache__", ".git", ".ipynb_checkpoints",
             "build", "dist", ".mypy_cache", ".ruff_cache", ".pytest_cache", ".tox", "wandb", "mlruns", ".idea",
             ".vscode"}
MAX_BYTES = {".ipynb": 20_000_000}          # notebooks are mostly outputs, which are trimmed
DEFAULT_MAX_BYTES = 2_000_000
CODE_CHUNK = 3000                           # characters per chunk (a function rarely needs more)
WALK_THREADS = 16                           # folders listed / files read at once (waiting on the disk, not the CPU)
FIND_CHARS = 11000                          # find_text: most characters of hits, below the agent's 12,000 limit
FIND_LINE_CHARS = 300                       # ... of one line (minified code, data literals)
FIND_CONTEXT = 2                            # ... lines shown either side of a match
FILE_LIST_SECS = 600                        # ... how long the list of files (never their text) is reused
FILE_LIST_RETRY_SECS = 60                   # ... and how long if a search finds nothing or a listed file is gone
OUTPUT_CHARS = 300                          # notebook output kept per cell
LANG = {".py": "python", ".ipynb": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
        ".tsx": "typescript", ".sh": "shell", ".md": "markdown", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml"}

# ---------- secrets ----------
_SECRET_FILE = re.compile(
    r"(?:^|[._-])env(?:\.|$)|\.(pem|key|p12|pfx|jks)$|^id_(rsa|ed25519|ecdsa)|^\.netrc$|"
    r"(credential|secret|service[_-]?account)s?.*\.(json|ya?ml|toml|txt|ini|cfg|sh|py)$",
    re.IGNORECASE,
)
_SECRETS = [
    re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
        r"(?:(?!-----BEGIN )[\s\S])*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"
    ),
    re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@\"'<>]+:[^\s/@\"'<>]{4,}@[^\s/\"'<>]+", re.IGNORECASE),  # user:pass@host
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),                              # Google API key
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{30,}"),
    re.compile(r"\bsk-(?:ant-|proj-)?[0-9A-Za-z_\-]{20,}"),                # OpenAI / Anthropic
    re.compile(r"\bsk_(?:live|test)_[0-9A-Za-z]{16,}"),                    # Stripe
    re.compile(r"\bhf_[0-9A-Za-z]{30,}"),                                 # Hugging Face
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),                          # AWS access key id / STS
    re.compile(r"\b(?:glpat-[0-9A-Za-z_\-]{16,}|pypi-[0-9A-Za-z_\-]{20,}|npm_[0-9A-Za-z]{20,})"),
    re.compile(r"\bxox[abposr]-[0-9A-Za-z\-]{10,}"),                      # Slack
    re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,}"),                 # JSON web token
    re.compile(r"(?i)(?<=\bbearer )(?=[a-z._~+/=-]*\d)[\w.~+/=-]{20,}"),   # Authorization Bearer header
    re.compile(r"(?i)(?<=\bbasic )[A-Za-z0-9+/=]{16,}"),                   # Authorization Basic header
]
_SECRET_NAME = r"[\w-]{0,40}(?:api[_-]?key|secret|token|passw(?:or)?d|pwd)[\w-]{0,40}"
_ASSIGNED = re.compile(
    rf"(?i)\b({_SECRET_NAME})(['\"]?\]?\s*[:=]\s*)"
    r"(\"\"\"|'''|['\"`])([^\n]{6,}?)\3"
)
# without quotes, as in YAML, .ini, shell and command lines: api_key: x, export API_KEY=x, --api-key x
_BARE = re.compile(rf"(?i)(?<![\w-])(--|export[ \t]+)?({_SECRET_NAME})(['\"]?[ \t]*[:=][ \t]*|[ \t]+)"
                   r"([^\s<>{}()\[\]'\"`,;$=&*!][^\s<>{}()\[\]'\"`,;]{11,})(?=([ \t\r]*(?:#.*)?$)|[\s,;})'\"])", re.M)
_TOKENIZER = re.compile(r"(?i)tokeniz(?:er|ed|ation)s?")                  # in a name: about text, not a secret
_NOT_THE_SECRET = re.compile(r"(?i)[_-](?:file|path|dir|url|uri|name|endpoint)$")     # token_url: where, not what
_URL = re.compile(r"https?://[^@]*")                                      # user:password@ in it would be a secret
_ATTRIBUTE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|\w*(?:Tensor|Array)")        # config.key2, Float32Tensor


_SPECIAL_TOKEN = re.compile(r"(?i)(pad|eos|bos|unk|sep|cls|mask|start|end|special)_?tokens?$|token_?(id|ids|type)")
_SECRET_VALUE = re.compile(r"(?=[^\s<>{}]*\d)(?=[^\s<>{}]*[A-Za-z])[^\s<>{}]{12,}")   # 12+ chars, letters+digits
_QUOTED_SECRET_VALUE = re.compile(
    r"(?:(?=[^\s<>{}]*\d)(?=[^\s<>{}]*[A-Za-z])[^\s<>{}]{8,}|[A-Za-z0-9_\-/+=]{16,}|[^\r\n<>{}]{16,})"
)


def is_secret_file(p: Path) -> bool:
    return bool(_SECRET_FILE.search(p.name))


def _may_be_secret(name: str, value: str, *, quoted: bool = False) -> bool:
    """The name says secret and the value looks like one (not pad_token = "<eos>")."""
    if not (re.search(_SECRET_NAME, _TOKENIZER.sub("", name), re.I) and not _SPECIAL_TOKEN.search(name)):
        return False
    if _NOT_THE_SECRET.search(name) or _URL.fullmatch(value):
        return False
    if quoted:
        if any(ch in value for ch in "<>{}") or value.strip().lower() in ("changeme", "your_api_key", "placeholder"):
            return False
        if " " in value and not re.search(r"passw(?:or)?d|pwd|secret", name, re.I):
            return False
        return bool(_QUOTED_SECRET_VALUE.fullmatch(value))
    return bool(_SECRET_VALUE.fullmatch(value))


def _bare_secret(m) -> bool:
    """Is the unquoted value of this _BARE match a secret? In Python it can also be a variable (token = batch_v2), so
    where the line could be Python, only a value that looks random counts."""
    prefix, name, sep, value, rest_empty = m.groups()
    sep = sep.strip("'\" \t")
    if not _may_be_secret(name, value) or (not sep and prefix != "--") \
            or _NOT_THE_SECRET.search(name):
        return False
    if prefix or (sep == "=" and name.isupper()):
        return True
    if re.fullmatch(r"\w*(?:Tensor|Array)", value):
        return False
    if sep == ":" and rest_empty is not None:
        return True
    if _ATTRIBUTE.fullmatch(value):
        return False
    return len(re.findall(r"\d+", value)) >= 3


def redact(text: str, keep_lines: bool = False) -> tuple[str, int]:
    """Replace secret-looking values with <redacted>. Returns (text, how many were replaced).
    keep_lines: a multi-line key leaves its line breaks behind, so later line numbers still match the file."""
    n = 0
    for i, pat in enumerate(_SECRETS):
        if i == 0 and "-----END " not in text:          # fast path avoids scanning files without PEM end markers
            continue
        text, k = pat.subn(lambda m: "<redacted>" + "\n" * (m[0].count("\n") if keep_lines else 0), text)
        n += k
    hits = 0

    def assigned(m):
        nonlocal hits
        if not _may_be_secret(m[1], m[4], quoted=True):
            return m[0]
        hits += 1
        return f"{m[1]}{m[2]}{m[3]}<redacted>{m[3]}"

    def bare(m):
        nonlocal hits
        if not _bare_secret(m):
            return m[0]
        hits += 1
        return f"{m[1] or ''}{m[2]}{m[3]}<redacted>"

    text = _BARE.sub(bare, _ASSIGNED.sub(assigned, text))
    return text, n + hits


# ---------- walking ----------
def _list_dir(folder: str) -> tuple[list, list]:
    """(subfolders to visit, code files) of one folder. Links are not followed, to folders or to files: one in a cloned
    repo could point at a private file elsewhere. An unreadable folder counts as empty."""
    folders, files = [], []
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                p = Path(e.path)
                try:
                    if e.is_symlink():
                        continue
                    if e.is_dir():
                        if not (e.name in SKIP_DIRS or e.name.startswith(".")
                                or "site-packages" in e.name or p in CODE_SKIP_DIRS):
                            folders.append(e.path)
                    elif (p.suffix.lower() in CODE_EXTS and not is_secret_file(p) and not e.name.startswith("~$")
                          and e.stat().st_size <= MAX_BYTES.get(p.suffix.lower(), DEFAULT_MAX_BYTES)):
                        files.append(p)
                except OSError:
                    pass
    except OSError:
        pass
    return folders, files


def walk(root: Path):
    """Every code file under root, skipping environments, caches, hidden folders and secret files.
    Folders are listed in parallel: on a Windows drive under WSL each one takes ~20 ms, which adds up to ~40 s
    one by one for 1,800 folders and ~4 s with threads."""
    level = [str(root)]
    with ThreadPoolExecutor(WALK_THREADS) as ex:
        while level:
            listed = list(ex.map(_list_dir, level))
            for _, files in listed:
                yield from files
            level = [d for folders, _ in listed for d in folders]


def _rel(p: Path) -> str:
    for root in CODE_DIRS:
        try:
            return str(p.relative_to(root))
        except ValueError:
            continue
    return p.name


# ---------- chunking ----------
def _split_lines(text: str, start: int) -> list:
    """(text, first line) pieces of at most CODE_CHUNK characters, cut at line boundaries."""
    pieces, buf, first = [], [], start
    for i, line in enumerate(text.splitlines(), start):
        if buf and sum(len(x) + 1 for x in buf) + len(line) > CODE_CHUNK:
            pieces.append(("\n".join(buf), first))
            buf, first = [], i
        buf.append(line[:CODE_CHUNK])
    return pieces + ([("\n".join(buf), first)] if buf else [])


def _start_line(node: ast.AST) -> int:
    """1-based start line including any decorators (even multi-line ones)."""
    decs = getattr(node, "decorator_list", None)
    return min((d.lineno for d in decs), default=node.lineno) if decs else node.lineno


def _python_units(src: str) -> list:
    """[(symbol, first line, code)] for a Python file: header, functions, classes or their methods."""
    tree = ast.parse(src)
    lines = src.splitlines()

    def seg(node: ast.AST) -> str:
        return "\n".join(lines[_start_line(node) - 1: node.end_lineno])

    units, header = [], []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            units.append((node.name, _start_line(node), seg(node)))
        elif isinstance(node, ast.ClassDef):
            cls_start = _start_line(node)
            code = seg(node)
            if len(code) <= CODE_CHUNK:
                units.append((node.name, cls_start, code))
            else:                                    # big class: its header + fields, then each method on its own
                first_method = next((sub for sub in node.body
                                     if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
                body_start = _start_line(first_method) - 1 if first_method else node.end_lineno
                units.append((node.name, cls_start, "\n".join(lines[cls_start - 1:body_start])))
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        units.append((f"{node.name}.{sub.name}", _start_line(sub), seg(sub)))
        else:
            header.append(seg(node))
    if header:
        units.insert(0, ("<module>", 1, "\n".join(header)))
    return units


def _notebook_units(raw: str) -> tuple[list, int]:
    """([(symbol, first cell number, text)], redacted_count) packing consecutive cells, redacting before trim."""
    cells = json.loads(raw).get("cells", [])
    units, buf, first, total_redacted = [], [], 1, 0
    for n, cell in enumerate(cells, 1):
        src, n_src = redact("".join(cell.get("source", [])))
        total_redacted += n_src
        out = []
        for o in cell.get("outputs", []) if cell.get("cell_type") == "code" else []:
            text = o.get("text") or (o.get("data") or {}).get("text/plain") or ""
            out.append("".join(text) if isinstance(text, list) else str(text))
        block = src.strip()
        if out and "".join(out).strip():
            red_out, n_out = redact("".join(out).strip())
            total_redacted += n_out
            block += "\n# output:\n" + red_out[:OUTPUT_CHARS]
        if not block:
            continue
        if buf and sum(len(b) for b in buf) + len(block) > CODE_CHUNK:
            units.append((f"cells {first}-{n - 1}", first, "\n\n".join(buf)))
            buf, first = [], n
        buf.append(block[:CODE_CHUNK])
    if buf:
        units.append((f"cells {first}-{len(cells)}", first, "\n\n".join(buf)))
    return units, total_redacted


def _block_units(src: str) -> list:
    """[(symbol, first line, text)] for any other file: blank-line blocks packed up to CODE_CHUNK."""
    units, buf, first, line = [], [], 1, 1
    for block in re.split(r"\n\s*\n", src):
        if buf and sum(len(b) + 2 for b in buf) + len(block) > CODE_CHUNK:
            units.append((f"lines {first}-{line - 1}", first, "\n\n".join(buf)))
            buf, first = [], line
        buf.append(block)
        line += block.count("\n") + 2
    if buf:
        units.append((f"lines {first}-{line}", first, "\n\n".join(buf)))
    return units


def pieces(p: Path) -> list:
    """[(chunk text, metadata)] for one file, secrets redacted BEFORE chunking so multi-line secrets
    (e.g. 4096-bit PEM private keys) can never evade redaction across chunk boundaries."""
    try:
        src = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    ext = p.suffix.lower()
    redacted = 0
    if ext == ".ipynb":
        try:
            units, redacted = _notebook_units(src)
        except (SyntaxError, ValueError):
            src, redacted = redact(src, keep_lines=True)
            units = _block_units(src)
    else:
        src, redacted = redact(src, keep_lines=True)
        try:
            units = _python_units(src) if ext == ".py" else _block_units(src)
        except (SyntaxError, ValueError):                    # broken .py: plain blocks instead
            units = _block_units(src)
    rel, out = _rel(p), []
    for symbol, line, code in units:
        for k, (part, first) in enumerate(_split_lines(code, line) if len(code) > CODE_CHUNK else [(code, line)]):
            if not part.strip():
                continue
            part, n = redact(part)
            redacted += n
            name = symbol if k == 0 else f"{symbol} (part {k + 1})"
            out.append((f"# {rel} :: {name} (line {first})\n{part}",
                        {"symbol": name, "line": first, "lang": LANG.get(ext, ext.lstrip(".")), "rel_path": rel}))
    if redacted:
        log.warning("redacted %d secret-looking value(s) in %s", redacted, rel, extra={"json_fields": {
            "event": "code_redacted", "path": rel, "count": redacted}})
    return out


# ---------- live search on disk (no index, no model) ----------
_files, _files_lock = {"at": 0.0, "paths": []}, threading.Lock()


def _code_files(max_age: float = FILE_LIST_SECS) -> list:
    """Every file under CODE_DIRS. The list is reused for max_age seconds, since listing the folders is the slow
    part; the files themselves are read on every search, so an edit is always seen."""
    with _files_lock:
        if not _files["paths"] or time.monotonic() - _files["at"] > max_age:
            paths = list(dict.fromkeys(p for root in CODE_DIRS for p in walk(root)))      # roots may overlap
            _files.update(at=time.monotonic(), paths=paths)
        return _files["paths"]


def _symbols(src: str) -> list:
    """[(first line, last line, symbol)] of a Python file, methods after their class; [] if it doesn't parse."""
    try:
        body = ast.parse(src).body
    except (SyntaxError, ValueError, RecursionError):
        return []
    functions, out = (ast.FunctionDef, ast.AsyncFunctionDef), []
    for node in body:
        if isinstance(node, (*functions, ast.ClassDef)):
            out.append((_start_line(node), node.end_lineno, node.name))
        if isinstance(node, ast.ClassDef):
            out += [(_start_line(m), m.end_lineno, f"{node.name}.{m.name}") for m in node.body
                    if isinstance(m, functions)]
    return out


def _find_in_file(p: Path, text: str, pattern: re.Pattern) -> list | None:
    """[{hit fields, "lines", "at"}] for each matching line of one file, secrets redacted before matching. None if the
    file is gone."""
    try:
        raw = p.read_text(encoding="utf-8", errors="ignore")
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError:
        return []
    notebook = p.suffix.lower() == ".ipynb"
    # cheap test first: only files holding the text are parsed and redacted (JSON escapes quotes and backslashes)
    needles = [json.dumps(text, ensure_ascii=a)[1:-1] for a in (True, False)] if notebook else [text]
    if not any(n in raw for n in needles):
        return []
    if notebook:
        try:
            cells = json.loads(raw).get("cells", [])
            parts = [(n, "".join(c.get("source", []))) for n, c in enumerate(cells, 1)]
        except (ValueError, AttributeError, TypeError):
            return []
    else:
        parts = [(0, raw)]
    rel, out = _rel(p), []
    for cell, src in parts:
        lines = redact(src, keep_lines=True)[0].split("\n")          # not splitlines: it also splits on form feeds
        matches = [i for i, line in enumerate(lines) if pattern.search(line)]
        symbols = _symbols(src) if matches and p.suffix.lower() == ".py" else []
        for i in matches:
            symbol = f"cell {cell}" if cell else "<module>" if p.suffix.lower() == ".py" else "<file>"
            symbol = next((s for a, b, s in reversed(symbols) if a <= i + 1 <= b), symbol)
            hit = {"path": str(p), "rel_path": rel, "name": p.name, "symbol": symbol, "line": i + 1}
            if cell:
                hit["chunk"] = cell                                  # lines count from 1 in every cell
            out.append({"hit": hit, "lines": lines, "at": i})
    return out


def _clip(line: str, pattern: re.Pattern) -> str:
    """A very long line cut to FIND_LINE_CHARS around its match."""
    if len(line) <= FIND_LINE_CHARS:
        return line
    m = pattern.search(line)
    start = max(0, (m.start() if m else 0) - FIND_LINE_CHARS // 3)
    return ("…" if start else "") + line[start:start + FIND_LINE_CHARS] + "…"


def find_text(text: str, whole_word: bool = True, max_results: int = 30) -> dict:
    """Every line holding `text` in the user's code files: {"hits", "total_matches"}, definitions first. The files are
    read now, but one created, renamed or moved after the list of files was made can be missing (see _code_files).
    `text` is matched literally, so a model-written pattern can't hang the search. When many hits don't fit, they
    all get less context instead of some being dropped: the point is to see every use."""
    if not text.strip() or "\n" in text:
        raise ValueError("text must be one non-empty line")
    word = re.escape(text)
    if whole_word:                       # only at ends that are word characters, so ".fit(" still works
        word = (r"(?<!\w)" if re.match(r"\w", text) else "") + word + (r"(?!\w)" if re.search(r"\w$", text) else "")
    pattern, defines = re.compile(word), re.compile(rf"\b(?:def|class)\s+{word}")

    def search(paths: list) -> list:
        with ThreadPoolExecutor(WALK_THREADS) as ex:
            return list(ex.map(lambda p: _find_in_file(p, text, pattern), paths))
    paths = _code_files()
    found = search(paths)
    if paths and (None in found or not any(found)):          # is the list out of date?
        newer = _code_files(FILE_LIST_RETRY_SECS)
        if newer is not paths:
            found = search(newer)
    found = [m for ms in found for m in ms or ()]
    found.sort(key=lambda m: (not defines.search(m["lines"][m["at"]]), m["hit"]["rel_path"],
                              m["hit"].get("chunk", 0), m["at"]))
    shown = found[:max(1, min(int(max_results), 30))]
    for context in range(FIND_CONTEXT, -1, -1):
        hits = [{**m["hit"], "text": "\n".join(_clip(line, pattern) for line in
                                               m["lines"][max(0, m["at"] - context): m["at"] + context + 1])}
                for m in shown]
        if len(json.dumps(hits, ensure_ascii=False)) <= FIND_CHARS:
            break
    return {"hits": hits, "total_matches": len(found)}


CODE = ChromaIndex("code", pieces=pieces,
                   title=lambda p, text, extra: f"title: {extra['rel_path']} :: {extra['symbol']} | text: {text}")


# module API used by ingest.py and tools.py (same names as the notes store)
def count() -> int:
    return CODE.count()


def indexed_files() -> dict:
    return CODE.indexed_files()


def delete_paths(paths) -> None:
    CODE.delete_paths(paths)


def upsert_file(p: Path, mtime: float) -> int:
    return CODE.upsert_file(p, mtime)


def warm() -> None:
    CODE.warm()


def keyword_index():
    return CODE.keyword_index()


def mark_ingested() -> None:
    CODE.mark_ingested()


def search(query: str, top_k: int = 5, file_type: str = "") -> list:
    return CODE.search(query, top_k, file_type)
