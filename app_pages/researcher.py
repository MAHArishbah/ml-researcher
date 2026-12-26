"""Researcher page (registered in ui.py): the chat with the research agent."""
import contextlib
import functools
import gc
import importlib
import inspect
import json
import logging
import os
import queue
import stat
import threading
import time
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from app_pages.login import require_login
from app_pages.module_check import remember_loaded_modules
from app_pages.shared import backend, list_threads
from ml_researcher import (
    attachments,
    audit,
    conversations,
    export,
    llm,
    memory,
    readers,
    sources,
    stt,
    study,
    tools,
    vectordb,
)
from ml_researcher import config as app_config
from ml_researcher.attachments import ALLOWED_TYPES_LABEL, MAX_DOC_BYTES, save_any_upload
from ml_researcher.guards import find_urls
from ml_researcher.llm import text_of
from ml_researcher.logging_config import setup_logging
from ml_researcher.render import FOUND_SOURCES_CSS, found_line, no_images, to_streamlit_md
from ml_researcher.runner import REPLY_NODES, TurnCancelled, run_turn
from ml_researcher.vision import _in_uploads, save_upload

require_login()
setup_logging(app="ui")

STEP_LABELS = {
    "vision": "Read the attached image",
    "read_file": "Read the attached file",
    "router": "Decided: research or answer",
    "planner": "Planned searches",
    "arxiv_researcher": "Searched arXiv",
    "notes_researcher": "Searched your notes",
    "github_researcher": "Searched GitHub",
    "youtube_researcher": "Searched YouTube",
    "code_researcher": "Searched your code",
    "web_researcher": "Web search (only for /web questions)",
    "activity_researcher": "Read your runs and commits",
    "reviewer": "Reviewed findings for gaps",
    "followup": "Follow-up search or Python check",
    "synthesizer": "Wrote study brief",
    "answer": "Answered from conversation",
    "export_help": "Pointed to the PDF button",
    "math_check": "Checked the math with SymPy",
    "imagine": "Generated illustration",
}
FINDINGS = [("arxiv_findings", "arXiv"), ("local_findings", "My notes"), ("code_findings", "My code"),
            ("github_findings", "GitHub"), ("youtube_findings", "YouTube")]
REDRAW_SECS = 0.1                            # re-render markdown at most 10x per second


class StoppableSaver(SqliteSaver):
    """Shares the base saver's connection + lock, but refuses writes once `stop` is set,
    so a stopped run can't add anything to the thread after it has been rolled back."""

    def __init__(self, base: SqliteSaver, stop: threading.Event):
        super().__init__(base.conn, serde=base.serde)
        self.lock, self.is_setup, self.stop = base.lock, True, stop

    def put(self, *args, **kwargs):
        with self.lock:
            if self.stop.is_set():
                raise TurnCancelled()
            return super().put(*args, **kwargs)

    def put_writes(self, *args, **kwargs):
        with self.lock:
            if self.stop.is_set():
                raise TurnCancelled()
            return super().put_writes(*args, **kwargs)


@st.cache_resource
def running() -> dict:
    """Conversations with a turn in progress, shared by every tab and session of this app. Two turns on one
    conversation both start from the same checkpoint and the later save drops the other's reply."""
    idle = threading.Event()
    idle.set()
    return {"threads": {}, "lock": threading.Lock(), "idle": idle}   # conversation -> token; idle when empty


def release(thread_id: str, token: object) -> None:
    """Free a conversation, but only if this turn still holds it (a later turn may hold it by now)."""
    reg = running()
    with reg["lock"]:
        if reg["threads"].get(thread_id) is token:
            del reg["threads"][thread_id]
            if not reg["threads"]:
                reg["idle"].set()


def starred_threads(saver) -> set:
    """Starred conversations: a small table in the same SQLite file as the checkpoints."""
    with saver.lock:
        saver.conn.execute("CREATE TABLE IF NOT EXISTS starred (thread_id TEXT PRIMARY KEY)")
        return {r[0] for r in saver.conn.execute("SELECT thread_id FROM starred")}


def set_star(saver, thread_id: str, on: bool):
    with saver.lock:
        if on:
            saver.conn.execute("INSERT OR IGNORE INTO starred VALUES (?)", (thread_id,))
        else:
            saver.conn.execute("DELETE FROM starred WHERE thread_id = ?", (thread_id,))
        saver.conn.commit()


def pick_thread(key: str):
    """A conversation picker changed: make its choice the current conversation."""
    if st.session_state.get(key):
        st.session_state.thread = st.session_state[key]
        st.session_state.focus_chat = True


def pick_conversation(thread_id: str):
    st.session_state.thread = thread_id
    st.session_state.focus_chat = True


def open_hit(thread_id: str, idx: int):
    """A search result was clicked: open its conversation and scroll to that message."""
    st.session_state.thread = thread_id
    st.session_state.focus = (thread_id, idx)


# scrolls the message marked by an anchor into view (st.html scripts run in the app's page or its frame)
SCROLL_TO_HIT_JS = """
<script>
setTimeout(() => {
  const d = window.parent && window.parent.document ? window.parent.document : document;
  const hit = d.getElementById("search-hit");
  if (hit) hit.scrollIntoView({behavior: "smooth", block: "start"});
}, 400);
</script>
"""

# puts the caret in the chat box (after starting or switching a conversation); retries until the box is drawn.
# Not on touch screens: focusing there pops up the on-screen keyboard over the conversation.
FOCUS_CHAT_JS = """
<script>
(() => {
  const w = window.parent && window.parent.document ? window.parent : window;
  if (w.matchMedia && w.matchMedia("(hover: none) and (pointer: coarse)").matches) return;
  let tries = 0;
  const t = setInterval(() => {
    const box = w.document.querySelector('[data-testid="stChatInputTextArea"]');
    if (box || ++tries > 40) { clearInterval(t); if (box) box.focus(); }
  }, 50);
})();
</script>
"""


def run_in_background(turn_graph, thread_id: str, prompt: str, images: list, files: list, stop: threading.Event,
                      events: queue.Queue, token: object, check_math: bool = False):
    """Worker thread: runs the turn and reports progress as (kind, value) events. No st.* calls here.
    It frees the conversation when the turn really ends: a page run that was cut off can't let a second turn
    start on the same conversation while this one is still working."""
    try:
        kw = {
            "on_step": lambda node, s: events.put(("step", (node, s))),
            "on_token": lambda text: events.put(("token", text)),
            "should_stop": stop.is_set,
            "on_notice": lambda message: events.put(("notice", message)),
            "images": images,
            "on_sources": lambda node, found: events.put(("sources", (node, found))),
            "files": files,
        }
        if "check_math" in inspect.signature(run_turn).parameters:
            kw["check_math"] = check_math
        if "on_route" in inspect.signature(run_turn).parameters:
            kw["on_route"] = load_search
        reply = run_turn(turn_graph, thread_id, prompt, **kw)
        events.put(("done", reply))
    except Exception as e:
        if not stop.is_set():
            events.put(("error", e))
    finally:
        release(thread_id, token)


def load_search(route: str):
    """Load the search indexes while the planner's model call runs; only research turns need them (~400 MB)."""
    if route == "research":
        threading.Thread(target=tools.warm_search, daemon=True).start()


@st.cache_resource(show_spinner=False)
def load_libraries() -> threading.Event:
    """Once per app process, after the first page is drawn: import what the first question needs in the background,
    so the page appears without waiting for it and the first answer doesn't either. It starts 2 s later, because
    Streamlit checks every loaded module as the page finishes and the two slow each other down; set() the returned
    event to start at once."""
    now = threading.Event()
    get_reg = globals().get("running")
    reg = get_reg() if callable(get_reg) else None

    def load():
        now.wait(2)
        remember_loaded_modules()                      # a click while this loads then only looks up the new ones
        for name in ("google.genai", "langchain.chat_models", "langchain_google_genai", "chromadb",
                     "ml_researcher.agents"):
            with contextlib.suppress(Exception):
                importlib.import_module(name)
        for model in (llm.FAST_LLM, llm.MAIN_LLM, llm.RESEARCH_LLM):
            with contextlib.suppress(Exception):       # e.g. no credentials: the first question reports it
                _ = model.bound                        # build the client; no request is sent
        with contextlib.suppress(Exception):           # fetch the Google token early; offline never blocks launch
            if any(llm.provider_of(m) == "google_genai" for m in (llm.FAST_LLM, llm.MAIN_LLM, llm.RESEARCH_LLM)):
                llm.google_credentials().refresh(None)
        remember_loaded_modules()                      # and the first click after it has nothing to look up
        # Streamlit runs a full garbage collection after every click. Set the loaded libraries (about 60,000
        # functions and classes that stay until the app closes) aside, so it only looks at what came later.
        # Only freeze when no answer is running in any session, so active turn objects are never frozen.
        if reg is not None:
            while True:
                with reg["lock"]:
                    if not reg["threads"]:
                        gc.collect()
                        gc.freeze()
                        break
                    idle = reg.get("idle")
                if idle is not None:
                    idle.wait()
                else:
                    threading.Event().wait(0.05)
        else:
            gc.collect()
            gc.freeze()
    threading.Thread(target=load, daemon=True).start()
    return now


def copy_button(text: str, key: str, reply_no: int | None = None, generated_images: list | None = None):
    """'Copy' menu with the raw text (markdown + LaTeX source) in a code block, which has a copy icon.
    reply_no (assistant replies only): the menu also has '⬇ PDF', the reply typeset by pandoc + XeLaTeX. The PDF
    is built only when that button is clicked (a callable `data`, run off the script thread) and cached."""
    with st.popover("Copy / PDF" if reply_no else "Copy", icon=":material/content_copy:", type="tertiary", key=key):
        if reply_no:
            thread = st.session_state.thread
            title = f"{thread}: reply {reply_no}"
            pdf_md = export.reply_markdown(text, generated_images) if generated_images else text
            st.download_button("⬇ PDF", data=lambda: export.to_pdf(pdf_md, title), mime="application/pdf",
                               file_name=export.file_name(thread, reply_no), key=f"{key}_pdf", on_click="ignore",
                               help="Download this reply as a PDF, equations typeset with LaTeX"
                               if export.AVAILABLE else f"PDF export needs pandoc + XeLaTeX: {export.INSTALL}")
        st.code(text, language="markdown", wrap_lines=True)


def _js_json(obj) -> str:
    """Serialize JSON safely for an inline <script> passed through Streamlit's DOMPurify sanitizer.
    DOMPurify's SAFE_FOR_XML check deletes any <script> whose text matches `/<[/\\w!]/` (e.g. math like `F<d`
    or `<tag>`), so escape `<`, `>`, and `&` as JS Unicode escapes."""
    return (
        json.dumps(obj)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


# ↑ / ↓ in the chat box step through this conversation's earlier prompts (like a terminal). ↑ only acts with the
# caret on the first line and ↓ on the last, so multi-line editing still works; ↓ past the newest restores the draft.
PROMPT_HISTORY_JS = """
<script>
(() => {
  const w = window.parent && window.parent.document ? window.parent : window;
  w.__promptHistory = %s;
  w.__historyIndex = w.__promptHistory.length;
  if (w.__historyHooked) return;
  w.__historyHooked = true;
  const setValue = (box, text) => {
    const prev = box.value;
    Object.getOwnPropertyDescriptor(w.HTMLTextAreaElement.prototype, "value").set.call(box, text);
    if (box._valueTracker) box._valueTracker.setValue(prev);
    box.dispatchEvent(new w.Event("input", {bubbles: true}));
    box.setSelectionRange(text.length, text.length);
  };
  w.document.addEventListener("keydown", (e) => {
    const box = e.target;
    if (!box.matches || !box.matches('[data-testid="stChatInputTextArea"]')) return;
    if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
    if (e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return;
    const hist = w.__promptHistory || [], v = box.value;
    if (e.key === "ArrowUp") {
      if (v.slice(0, box.selectionStart).includes("\\n") || w.__historyIndex === 0 || !hist.length) return;
      if (w.__historyIndex === hist.length) w.__historyDraft = v;
      w.__historyIndex -= 1;
    } else {
      if (v.slice(box.selectionEnd).includes("\\n") || w.__historyIndex >= hist.length) return;
      w.__historyIndex += 1;
    }
    e.preventDefault();
    setValue(box, w.__historyIndex < hist.length ? hist[w.__historyIndex] : (w.__historyDraft || ""));
  }, true);
})();
</script>
"""


# left-aligned, row-like result buttons inside the search dialog (Streamlit centres button labels by default)
SEARCH_CSS = """
<style>
div[role="dialog"] [data-testid="stBaseButton-tertiary"] { justify-content: flex-start; width: 100%;
  padding: 0.35rem 0.5rem; border-radius: 0.5rem; }
div[role="dialog"] [data-testid="stBaseButton-tertiary"] p { text-align: left; }
div[role="dialog"] [data-testid="stBaseButton-tertiary"]:hover { background: rgba(127, 127, 127, 0.15); }
</style>
"""

# Wires the '+' button inside st.chat_input so:
#   1. Hovering over '+' shows ONLY "Add attachments" (replaces Streamlit's long "Upload or drag and drop..." tooltip).
#   2. Clicking '+' opens our custom File Picker popover anchored right above '+' (where allowed types are shown).
PLUS_PICKER_HTML = """
<style>
.st-key-attach_popover {
  position: fixed !important; height: 1px !important; min-height: 0 !important; width: 1px !important;
  margin: 0 !important; padding: 0 !important; z-index: -1 !important;
  overflow: hidden !important; opacity: 0 !important; pointer-events: none !important;
}
</style>
<script>
(() => {
  const w = window.parent && window.parent.document ? window.parent : window;
  const doc = w.document;
  const fixPlusButton = () => {
    doc.querySelectorAll('[data-testid="stChatInputFileUploadButton"] button').forEach((btn) => {
      if (btn.getAttribute("aria-label") !== "Add attachments") {
        btn.setAttribute("aria-label", "Add attachments");
      }
    });
    doc.querySelectorAll('[data-testid="stTooltipContent"]').forEach((tip) => {
      const t = (tip.textContent || "").trim();
      if (t.startsWith("Upload or drag and drop")) {
        tip.textContent = "Add attachments";
      }
    });
  };
  fixPlusButton();
  if (!w.__mlrPlusHooked) {
    w.__mlrPlusHooked = true;
    new w.MutationObserver(fixPlusButton).observe(doc.body, {childList: true, subtree: true, characterData: true});
    let wasOpen = false;
    const triggerSel = '.st-key-attach_popover [data-testid="stPopoverButton"], .st-key-attach_popover button';
    doc.addEventListener("pointerdown", (e) => {
      if (!e.target.closest || !e.target.closest('[data-testid="stChatInputFileUploadButton"]')) return;
      const trigger = doc.querySelector(triggerSel);
      wasOpen = Boolean(trigger && trigger.getAttribute("aria-expanded") === "true");
    }, true);
    doc.addEventListener("click", (e) => {
      const plus = e.target.closest && e.target.closest('[data-testid="stChatInputFileUploadButton"]');
      if (!plus) return;
      const trigger = doc.querySelector(triggerSel);
      if (!trigger) return;
      e.preventDefault();
      e.stopPropagation();
      e.stopImmediatePropagation();
      if (!wasOpen && trigger.getAttribute("aria-expanded") !== "true") {
        const rect = plus.getBoundingClientRect();
        const wrap = trigger.closest(".st-key-attach_popover");
        if (wrap) {
          wrap.style.left = `${Math.round(rect.left)}px`;
          wrap.style.top = `${Math.round(rect.top - 6)}px`;
          wrap.style.width = `${Math.max(1, Math.round(rect.width))}px`;
        }
        trigger.click();
      }
      wasOpen = false;
    }, true);
  }
})();
</script>
"""


@st.dialog("Search", width="large")
def search_dialog():
    """Ctrl+K palette: recent conversations while the box is empty; message hits, grouped by conversation,
    as you type. Clicking a row opens it (scrolled to the message); Esc closes."""
    st.html(SEARCH_CSS)
    query = st.text_input("Search", key="search_q", live=True, label_visibility="collapsed",
                          placeholder='Search messages: words, "a phrase", prefix*')
    scope = st.segmented_control("Scope", ["All conversations", "This conversation"], key="search_scope",
                                 default="All conversations", label_visibility="collapsed")
    if not query.strip():
        st.caption("Recents")
        for t in threads[:8]:
            if st.button(no_images(t), key=f"recent_{t}", type="tertiary", icon=":material/chat_bubble:",
                         on_click=pick_conversation, args=(t,)):
                st.rerun()                           # closes the dialog
        return
    with saver.lock:
        conversations.sync(saver.conn, graph)        # re-indexes only conversations changed since last time
        hits = conversations.search(saver.conn, graph, query,
                                    st.session_state.thread if scope == "This conversation" else None)
    if not hits:
        st.caption("No matching messages.")
    by_convo = {}                                    # best-ranked conversation first, its hits in rank order
    for h in hits:
        by_convo.setdefault(h["thread_id"], []).append(h)
    for t, group in by_convo.items():
        st.caption(no_images(f"{t} · {len(group)} match{'es' if len(group) > 1 else ''}"))
        for h in group:
            label = no_images(h["snippet"].replace("\n", " ").replace("$", "\\$"))      # raw text: no half-cut LaTeX
            icon = ":material/person:" if h["role"] == "user" else ":material/smart_toy:"
            if st.button(label, key=f"hit_{t}_{h['idx']}", type="tertiary", icon=icon, wrap=True,
                         help=no_images(f"{'Your question' if h['role'] == 'user' else 'Reply'} "
                                        f"#{h['idx'] + 1} in {t}"),
                         on_click=open_hit, args=(t, h["idx"])):
                st.rerun()                           # closes the dialog; the callback already opened the hit
    st.caption("Esc to close")


@st.cache_resource(ttl=600, show_spinner=False)
def indexed_names() -> dict:
    """File name -> paths for every file in the notes and code indexes (refreshed every 10 minutes)."""
    from ml_researcher import codeindex
    paths = []
    for index_files in (vectordb.indexed_files, codeindex.indexed_files):
        with contextlib.suppress(Exception):             # an index that isn't built yet
            paths += list(index_files())
    return sources.name_index(paths)


@functools.lru_cache(maxsize=32)
def _resolve_root(root_str: str) -> Path | None:
    """Resolve an allowed root directory once (avoids repeated WSL /mnt/* lstat walks on every render)."""
    try:
        return Path(root_str).resolve()
    except (OSError, ValueError):
        return None


def _allowed_roots_key(*, allow_uploads: bool = False) -> tuple[str, ...]:
    roots = [str(app_config.DOCS_DIR), *(str(d) for d in app_config.CODE_DIRS)]
    if allow_uploads:
        roots.append(str(attachments.DOC_DIR))
    return tuple(roots)


def _safe_local_file(path: str | Path, *, allow_uploads: bool = False) -> Path | None:
    """Resolve a local file path ONLY if it is a regular non-symlink file inside DOCS_DIR, CODE_DIRS
    (or attachments.DOC_DIR when allow_uploads=True) and is not a secret file."""
    if not path:
        return None
    try:
        raw = Path(path)
        if ".." in raw.parts:
            return None
        from ml_researcher import codeindex
        if codeindex.is_secret_file(raw):
            return None
        # Single lstat rejects missing files, directories, and direct symlinks before doing a full resolve().
        st_info = os.lstat(raw)
        if stat.S_ISLNK(st_info.st_mode) or not stat.S_ISREG(st_info.st_mode):
            return None
        resolved = raw.resolve()
        if codeindex.is_secret_file(resolved):
            return None
        for root_str in _allowed_roots_key(allow_uploads=allow_uploads):
            root_resolved = _resolve_root(root_str)
            if root_resolved is not None:
                with contextlib.suppress(OSError, ValueError):
                    if resolved.is_relative_to(root_resolved):
                        return resolved
    except (OSError, ValueError):
        return None
    return None


@st.cache_data(ttl=120, show_spinner=False)
def _cached_safe_local_file(path: str, roots_key: tuple[str, ...]) -> str | None:
    """Cached render-time availability check for Sources panels (avoids hundreds of slow /mnt/* syscalls per rerun).
    Actual file reads in `_download` and `pdf_preview_dialog` always re-verify via uncached `_safe_local_file`."""
    _ = roots_key
    p = _safe_local_file(path, allow_uploads=False)
    return str(p) if p is not None else None


def _download(path: str):
    def _read() -> bytes:
        safe = _safe_local_file(path, allow_uploads=False)
        if safe is None:
            raise FileNotFoundError("File is outside allowed Notes/Code folders or unavailable.")
        return safe.read_bytes()
    return _read


@st.dialog("📄 PDF Page Preview", width="large")
def pdf_preview_dialog(path: str, initial_page: int = 1):
    """Inline PyMuPDF page viewer + extracted page text/tables so users can inspect equations without downloading."""
    p = _safe_local_file(path, allow_uploads=True)
    if p is None or p.suffix.lower() != ".pdf":
        st.warning("This PDF file is no longer available on disk.")
        return
    try:
        total = max(1, readers.pdf_page_count(p))
        start = min(max(1, int(initial_page or 1)), total)
        page_no = int(st.number_input(
            f"Page (1–{total}) of {p.name}", min_value=1, max_value=total, value=start, step=1,
            key=f"pdf_prev_pg_{hash(path)}",
        ))
        png = readers.pdf_page_png(p, page_no, dpi=140)
        st.image(png, caption=no_images(f"{p.name} — Page {page_no} of {total}"))
        with st.expander("Extracted text & tables on this page"):
            st.markdown(to_streamlit_md(readers.pdf_page_text(p, page_no) or "(no extractable text on this page)"))
    except Exception as e:
        st.error(no_images(f"Could not render PDF preview: {e}"))


def _promote_doc_button(file_meta: dict, btn_key: str):
    """One-click 'Save to Notes' button: copies an attached document into DOCS_DIR/Imported and indexes it."""
    if st.button("📥 Save to Notes", key=btn_key, type="tertiary",
                 help="Copy into your Notes folder and index into ChromaDB for future research"):
        try:
            with st.spinner("Indexing into Notes…"):
                res = attachments.promote_to_notes(file_meta)
            indexed_names.clear()
            _cached_safe_local_file.clear()
            st.session_state.memory_note = (
                f"Saved **{res['name']}** to your Notes library and indexed {res['chunks']} chunks."
            )
            st.rerun()
        except Exception as e:
            st.error(no_images(f"Could not index into Notes: {e}"))


def sources_panel(message, key: str):
    """Persistent unified 'Sources & Research Trace' panel under every assistant reply:
    verified external links (Papers, GitHub, Videos, Web), cited local notes/code with PDF page preview & passages,
    attached files used, and the turn's step-by-step research trace."""
    text = text_of(message) if not isinstance(message, str) else message
    extra = (getattr(message, "additional_kwargs", None) or {}) if not isinstance(message, str) else {}
    trace = extra.get("trace") if isinstance(extra.get("trace"), dict) else {}

    raw_urls = trace.get("links") if trace else [u.rstrip(".,;:!?)") for u in find_urls(text)]
    url_groups = sources.group_urls(raw_urls or [])

    hits = (trace.get("source_hits") if trace else (values.get("source_hits") or [])) or []
    local_entries = list(sources.cited(text, indexed_names()))
    seen_paths = {p for _, paths in local_entries for p in paths}
    # Files read for THIS reply are listed even if uncited, but only when the reply carries its own trace. Older
    # replies (no trace) fall back to the latest research turn's passages, which belong to another reply: there,
    # show passages only under files this reply's text actually cites, as before.
    if trace:
        for h in hits:
            p = h.get("path")
            name = h.get("name") or (Path(p).name if p else "")
            if p and name and p not in seen_paths:
                local_entries.append((name, [p]))
                seen_paths.add(p)

    attached_docs = [f for f in (trace.get("attached_files") or []) if isinstance(f, dict) and f.get("name")]
    trace_steps = trace.get("steps") or []
    trace_nodes = trace.get("by_node") or []

    total_sources = sum(len(v) for v in url_groups.values()) + len(local_entries) + len(attached_docs)
    if total_sources == 0 and not trace_steps:
        return

    title = (f"🔗 Sources & Research Trace ({total_sources})" if total_sources
             else f"🔎 Research Trace ({len(trace_steps)} steps)")
    with st.expander(title):
        if total_sources and trace_steps:
            src_tab, trace_tab = st.tabs([f"🔗 Sources ({total_sources})", f"⏱ Trace ({len(trace_steps)} steps)"])
        elif total_sources:
            src_tab, trace_tab = st.container(), None
        else:
            src_tab, trace_tab = None, st.container()

        if src_tab is not None:
            with src_tab:
                if url_groups:
                    for cat, urls in url_groups.items():
                        st.caption(f"**{cat}** ({len(urls)})")
                        if line := found_line(cat, {"links": urls}):
                            st.html(line)

                if local_entries:
                    st.caption(f"**Your Notes & Code** ({len(local_entries)})")
                    roots_key = _allowed_roots_key(allow_uploads=False)
                    for f_no, (name, paths) in enumerate(local_entries):
                        for p_no, path in enumerate(paths):
                            p_obj = Path(path)
                            safe_str = _cached_safe_local_file(str(path), roots_key)
                            exists = safe_str is not None
                            file_hits = sources.passages(hits, [path])
                            first_page = next((int(h["page"]) for h in file_hits if h.get("page")), 1)
                            is_pdf = bool(safe_str and safe_str.lower().endswith(".pdf"))
                            cols = st.columns([5, 1, 1] if (is_pdf and exists) else [5, 1])
                            cols[0].markdown(no_images(f"**{name}**"))
                            cols[0].caption(no_images(p_obj.parent))
                            if is_pdf and exists and cols[1].button(
                                "👁 Preview", key=f"{key}_prev_{f_no}_{p_no}", type="tertiary",
                                help=no_images(f"Preview {name} (page {first_page}) inline"),
                            ):
                                pdf_preview_dialog(path, first_page)
                            cols[-1].download_button(
                                "Open", data=_download(path), file_name=name, key=f"{key}_{f_no}_{p_no}",
                                on_click="ignore", disabled=not exists,
                                icon=":material/download:", help="Download this file to open it",
                            )
                            for h in file_hits:
                                loc = []
                                if h.get("section"):
                                    loc.append(str(h["section"]))
                                if h.get("page"):
                                    loc.append(f"page {h['page']}")
                                if h.get("symbol"):
                                    loc.append(f"{h['symbol']} · line {h.get('line', '?')}")
                                elif not loc:
                                    loc.append(f"passage {h.get('chunk', 0) + 1}")
                                st.caption(no_images(f"Read by the researcher: {' · '.join(loc)}"))
                                st.markdown(to_streamlit_md(h["text"][:1500] + ("…" if len(h["text"]) > 1500 else "")))
                    if not hits and not trace:
                        st.caption("Passages are kept for the latest research turn unless saved in the turn trace.")

                if attached_docs:
                    st.caption(f"**Attached Files** ({len(attached_docs)})")
                    for a_no, f in enumerate(attached_docs):
                        p_str = f.get("path", "")
                        p_obj = attachments._in_doc_dir(p_str) if p_str else None
                        exists = p_obj is not None
                        cov = f" — {f['coverage']}" if f.get("coverage") else ""
                        cols = st.columns([4, 1, 1])
                        cols[0].markdown(no_images(f"📄 **{f['name']}**{cov}"))
                        if (exists and p_obj.suffix.lower() == ".pdf"
                                and cols[1].button("👁 Preview", key=f"{key}_att_prev_{a_no}", type="tertiary")):
                            pdf_preview_dialog(p_str, 1)
                        if exists and p_obj.suffix.lower() in readers.EXTS:
                            with cols[2]:
                                _promote_doc_button(f, f"{key}_att_prom_{a_no}")

        if trace_tab is not None:
            with trace_tab:
                by_node_map: dict[str, list[dict]] = {}
                for entry in trace_nodes:
                    by_node_map.setdefault(entry.get("node", ""), []).append(entry.get("found") or {})
                for s in trace_steps:
                    node = s.get("node", "")
                    mark = {"ok": "✓", "degraded": "⚠", "error": "✗"}.get(s.get("status", "ok"), "✓")
                    dur = f" ({s['duration_ms']:,} ms)" if isinstance(s.get("duration_ms"), int) else ""
                    st.write(no_images(f"{mark} {STEP_LABELS.get(node, node)}{dur}"))
                    if by_node_map.get(node):
                        found_item = by_node_map[node].pop(0)
                        if line := found_line(node, found_item):
                            st.html(line)
                # Sources whose node isn't one of the listed steps (background agents name steps in prose,
                # e.g. "Scanning arXiv…", but file sources under arxiv_researcher): show them after the steps.
                for node, leftovers in by_node_map.items():
                    for found_item in leftovers:
                        if line := found_line(node, found_item):
                            st.caption(no_images(f"Found by {STEP_LABELS.get(node, node)}"))
                            st.html(line)


def brief_panel(values: dict):
    """Sidebar: check the latest brief's source claims against its findings (one judge call, on click)."""
    key = f"audit_{st.session_state.thread}_{hash(values['brief'])}"
    if st.button("🔍 Check the brief's claims", key=f"btn_{key}", type="tertiary",
                 help="An LLM judge checks what the brief says about each paper, repo, video and note "
                      "against the findings it was written from (one model call)"):
        with st.spinner("Checking claims…"):
            try:
                st.session_state[key] = audit.audit_brief(values["brief"], audit.findings_of(values))
            except Exception as e:
                st.session_state[key] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    if not (res := st.session_state.get(key)):
        return
    if "error" in res:
        st.caption(no_images(f"Check failed: {res['error']}"))
        return
    checked = res["supported"] + res["unsupported"]
    label = (f"✓ All {checked} source claims supported" if not res["unsupported"] else
             f"⚠ {res['unsupported']} of {checked} source claims unsupported")
    with st.expander(label, expanded=bool(res["unsupported"])):
        for c in sorted(res["claims"], key=lambda c: c["verdict"] == "supported"):
            mark = "✓" if c["verdict"] == "supported" else "⚠"
            st.markdown(to_streamlit_md(f"{mark} **{c['source']}**: {c['claim']}"))   # model text: never as HTML
            st.caption(to_streamlit_md(c["evidence"]))


def memory_panel():
    """Sidebar view of long-term memory: every profile fact and memory, each deletable."""
    with st.expander("🧠 Memory"):
        st.caption("Add **/memory** to a message to use it; **/remember** <fact> or **/remember** key: value to "
                   "add to it. Memories are also learned from every finished turn.")
        try:
            facts, memories = memory.profile(), memory.all_memories()
        except Exception as e:
            st.caption(f"memory unavailable: {e}")
            return
        for k, v in facts.items():
            left, right = st.columns([6, 1])
            left.markdown(to_streamlit_md(f"**{k}:** {v}"))
            right.button("✕", key=f"del_fact_{k}", type="tertiary", help="Delete this profile fact",
                         on_click=memory.set_profile, args=(k, None))
        if not facts and not memories:
            st.caption("Nothing remembered yet.")
        for m in memories[:50]:
            left, right = st.columns([6, 1])
            left.markdown(to_streamlit_md(m["text"]))
            left.caption(f"{m['kind']} · importance {m['importance']}")
            right.button("✕", key=f"del_mem_{m['id']}", type="tertiary", help="Forget this memory",
                         on_click=memory.delete, args=(m["id"],))
        if len(memories) > 50:
            st.caption(f"… and {len(memories) - 50} older memories")


def stop_and_edit():
    """Stop button callback (runs at the start of the next script run): put the prompt back for editing,
    and keep its attached images and documents for the resend."""
    st.session_state.chat_box = st.session_state.get("pending_prompt", "")
    st.session_state.pending_images = st.session_state.get("pending_turn_images", [])
    st.session_state.pending_files = st.session_state.get("pending_turn_files", [])
    st.session_state.focus_chat = True


def _file_badges(files: list) -> str:
    chips = []
    for f in files:
        name = f.get("name", "document") if isinstance(f, dict) else Path(str(f)).name
        chars = f.get("chars") if isinstance(f, dict) else None
        extra = f" ({chars:,} chars)" if isinstance(chars, int) else ""
        chips.append(f"📄 `{name}`{extra}")
    return no_images(" · ".join(chips))


def user_bubble(m, key_prefix: str = "ub"):
    """A question: the typed text, its attached images/files (with Preview & Save to Notes), and what was read."""
    extra = getattr(m, "additional_kwargs", None) or {}
    typed = extra.get("typed")
    full = text_of(m)
    st.markdown(to_streamlit_md(full if typed is None else typed))
    imgs, docs = extra.get("images") or [], extra.get("files") or []
    if not imgs and not docs:
        return
    if imgs:
        shown = [str(vp) for p in imgs if (vp := _in_uploads(p)) is not None]
        if shown:
            st.image(shown, width=320)
        if len(shown) < len(imgs):
            st.caption("(an attached image is no longer on disk)")
    if docs:
        st.caption(_file_badges(docs))
        live_docs = [
            (idx, f, vp)
            for idx, f in enumerate(docs)
            if isinstance(f, dict) and f.get("path") and (vp := attachments._in_doc_dir(f["path"])) is not None
        ]
        for idx, f, vp in live_docs:
            ext = vp.suffix.lower()
            if ext == ".pdf" or ext in readers.EXTS:
                c1, c2, _ = st.columns([1.3, 1.6, 5])
                if ext == ".pdf" and c1.button(
                    no_images(f"👁 Preview {f.get('name', 'PDF')[:22]}"), key=f"{key_prefix}_pdf_{idx}", type="tertiary"
                ):
                    pdf_preview_dialog(str(vp), 1)
                if ext in readers.EXTS:
                    with c2:
                        _promote_doc_button(f, f"{key_prefix}_prom_{idx}")
    extracted = full[len(typed or ""):].strip()
    if extracted:
        label = ("What the model read from the attachments" if (imgs and docs)
                 else f"What the model read from the attached file{'s' if len(docs) > 1 else ''}" if docs
                 else "What the model read from the image")
        with st.expander(label):
            st.markdown(to_streamlit_md(extracted))


def drop_attachments():
    st.session_state.pending_images = []
    st.session_state.pending_files = []
    st.session_state.cam_n = st.session_state.get("cam_n", 0) + 1     # a new key clears the camera widget


def discard_attachments():
    """User clicked ✕ on pending attachments: clear them and remove unreferenced temporary document uploads."""
    pending_docs = st.session_state.get("pending_files", [])
    drop_attachments()
    if pending_docs:
        used = {str(Path(p).resolve()) for p in conversations.docs_in_use(saver.conn, saver)}
        unused = [f for f in pending_docs if str(Path(f["path"]).resolve()) not in used]
        attachments.delete_doc_uploads(unused)


def roll_back(stop: threading.Event, pre_turn, thread_id: str):
    """Undo a turn that was stopped or failed: the pre-turn checkpoint becomes the latest again (or a brand-new
    thread is deleted), so the conversation never keeps a question without its answer."""
    with saver.lock:
        stop.set()                           # from here on the worker can't write to the thread
        if pre_turn:
            graph.update_state(pre_turn, None, as_node="__copy__")
        else:
            saver.delete_thread(thread_id)


@st.cache_resource
def prune_at_start() -> int:
    """Once per app process: drop the checkpoint history of every idle conversation (only its latest state is
    ever shown). Conversations saved in the last few minutes are skipped: a terminal-chat turn may be running.
    Also deletes attached images older than a day that no conversation uses (stopped/failed turns)."""
    with saver.lock:
        removed = conversations.prune(saver.conn, conversations.idle_threads(saver.conn, graph, set()))
        try:
            conversations.sweep_uploads(saver.conn, saver)
        except Exception as e:                       # housekeeping only: never block the app from starting
            logging.getLogger("ml_researcher.ui").warning("upload sweep failed: %s", e)
        return removed


@st.cache_data(ttl=120, show_spinner=False)
def _cached_chunk_count() -> int:
    return vectordb.count()


saver, graph = backend()
prune_at_start()
reg = running()
threads = list_threads(saver)
if q_thread := st.query_params.get("thread"):
    st.session_state.thread = str(q_thread)
    st.query_params.clear()
elif "thread" not in st.session_state:
    st.session_state.thread = threads[0] if threads else "default"

# ---------- sidebar: conversations + run details ----------
with st.sidebar:
    with st.form("new_thread", clear_on_submit=True, border=False):
        name = st.text_input("New conversation", placeholder="e.g. ggn-fisher")
        if st.form_submit_button("Start") and name.strip():
            st.session_state.thread = name.strip()
            st.session_state.focus_chat = True
    stars = starred_threads(saver)
    options = threads if st.session_state.thread in threads else [st.session_state.thread, *threads]
    starred, general = [t for t in options if t in stars], [t for t in options if t not in stars]  # newest first
    # Two pickers, one current conversation: the picker that holds it shows it, the other shows nothing.
    current = st.session_state.thread
    st.session_state.pick_starred = current if current in starred else None
    st.session_state.pick_general = current if current in general else None
    if starred:
        st.selectbox("★ Starred", starred, key="pick_starred", placeholder="Choose a starred conversation",
                     on_change=pick_thread, args=("pick_starred",))
    st.selectbox("Conversations", general, key="pick_general", placeholder="Choose a conversation",
                 on_change=pick_thread, args=("pick_general",))
    is_starred = st.session_state.thread in stars
    if st.button("★ Starred" if is_starred else "☆ Star", key="star", type="tertiary",
                 help="Unstar this conversation" if is_starred else "Star this conversation: it moves to the top"):
        set_star(saver, st.session_state.thread, not is_starred)
        st.rerun()
    with reg["lock"]:
        busy_here = st.session_state.thread in reg["threads"]
    if st.session_state.thread in threads:
        with st.popover("🗑 Delete conversation", type="tertiary", disabled=busy_here):
            st.write(no_images(f"Delete **{st.session_state.thread}**: its messages, search entries, star, memories "
                               "learned from it, review questions and attached images. This can't be undone."))
            if st.button("Delete for good", type="primary", key="delete_confirm"):
                with saver.lock:
                    conversations.forget(saver.conn, saver, st.session_state.thread)
                memory.forget_thread(st.session_state.thread)          # and what was learned from it
                study.forget_thread(study.connect(), st.session_state.thread)   # and its review questions
                remaining = list_threads(saver)
                st.session_state.thread = remaining[0] if remaining else "default"
                st.session_state.focus_chat = True
                st.rerun()
    if st.button("Search", icon=":material/search:", key="open_search", type="tertiary", shortcut="Ctrl+K",
                 help="Search every message in every conversation (Ctrl+K)"):
        search_dialog()
    try:
        st.caption(f"{_cached_chunk_count():,} chunks indexed")
    except Exception as e:
        st.caption(f"index unavailable: {e}")

config = {"configurable": {"thread_id": st.session_state.thread}}
values = graph.get_state(config).values

with st.sidebar:
    if values.get("topic"):
        st.divider()
        st.markdown(f"**Last topic:** {to_streamlit_md(values['topic'])}")
        if plan := values.get("search_plan"):
            with st.expander("Search queries"):
                for source, query in plan.items():
                    st.markdown(no_images(f"**{source}:** `{query}`"))
        for key, label in FINDINGS:
            if values.get(key):
                with st.expander(f"Raw findings: {label}"):
                    st.markdown(to_streamlit_md(values[key]))
    if values.get("brief"):                       # (older conversations may have a brief but no topic)
        brief_panel(values)
    if values.get("memory_used"):
        with st.expander("Memories used in the last turn"):
            for m in values["memory_used"]:
                st.markdown(to_streamlit_md(f"- {m['text']}"))
                st.caption(f"score {m['score']}")
    memory_panel()

# ---------- chat ----------
st.markdown(no_images(f"##### Conversation · `{st.session_state.thread}`"))
messages = values.get("messages", [])
focus = st.session_state.pop("focus", None)                     # (thread, position) of a clicked search hit
replies = 0                                                     # numbers the replies: reply 1, 2, ... (PDF names)
for n, m in enumerate(messages):
    with st.chat_message("user" if isinstance(m, HumanMessage) else "assistant"):
        if focus == (st.session_state.thread, n):
            st.html('<div id="search-hit"></div>')
            st.caption("🔎 Search result")
        if isinstance(m, HumanMessage):
            user_bubble(m, key_prefix=f"ub_{st.session_state.thread}_{n}")
            gen_imgs = None
        else:
            st.markdown(to_streamlit_md(text_of(m)))
            gen_imgs = (getattr(m, "additional_kwargs", None) or {}).get("generated_images") or []
            if gen_imgs:
                from ml_researcher.imagegen import GENERATED_CAPTION, _in_generated, for_display
                valid_gen = [str(p) for raw_p in gen_imgs if (p := _in_generated(raw_p)) is not None]
                for gp in valid_gen:
                    st.image(for_display(gp), caption=GENERATED_CAPTION)
                if len(valid_gen) < len(gen_imgs):
                    st.caption("(a generated illustration is no longer on disk)")
            sources_panel(m, key=f"src_{st.session_state.thread}_{n}")
        is_reply = not isinstance(m, HumanMessage)
        replies += is_reply
        copy_button(text_of(m), key=f"copy_{st.session_state.thread}_{n}",
                    reply_no=replies if is_reply else None, generated_images=gen_imgs if is_reply else None)
if focus and focus[0] == st.session_state.thread:
    st.html(SCROLL_TO_HIT_JS, unsafe_allow_javascript=True)

gaps = [] if busy_here else conversations.unanswered(messages)
if busy_here:
    st.info("A turn is running for this conversation in another tab. Wait for it to finish before asking here.")
elif gaps:
    st.warning(f"{len(gaps)} question(s) here never got an answer: a turn that ended without being undone "
               "(the app restarted mid-turn, or two turns ran at once). Removing them keeps the conversation "
               "clean; a question left at the end goes back in the box.")
    if st.button("Remove unanswered questions", key="drop_gaps"):
        last, last_imgs, last_docs = None, [], []
        if gaps[-1] == len(messages) - 1:
            extra_last = getattr(messages[-1], "additional_kwargs", None) or {}
            last = extra_last.get("typed", text_of(messages[-1]))
            last_imgs = [str(vp) for p in extra_last.get("images") or [] if (vp := _in_uploads(p)) is not None]
            last_docs = [f for f in extra_last.get("files") or []
                         if isinstance(f, dict) and attachments._in_doc_dir(f.get("path", "")) is not None]
        with saver.lock:
            conversations.remove_messages(graph, config, gaps)
            conversations.prune(saver.conn, [st.session_state.thread])
        if last is not None:
            st.session_state.restore_prompt = last
            if last_imgs:
                st.session_state.pending_images = last_imgs
            if last_docs:
                st.session_state.pending_files = last_docs
        st.rerun()
if note := st.session_state.pop("memory_note", None):     # set by /remember just before its rerun
    st.success(no_images(note))
if st.session_state.pop("turn_refused", False):
    st.warning("Not sent: a turn for this conversation is already running in another tab. "
               "Your question is back in the box.")

if messages and not isinstance(messages[-1], HumanMessage):
    left, right, _ = st.columns([1, 1, 3])
    left.download_button("Download last reply (.md)", text_of(messages[-1]),
                         file_name=f"{st.session_state.thread}.md", mime="text/markdown")
    convo_md, convo_title = export.conversation_markdown(messages), f"Conversation: {st.session_state.thread}"
    right.download_button("⬇ Whole conversation (PDF)", data=lambda: export.to_pdf(convo_md, convo_title),
                          file_name=export.file_name(st.session_state.thread), mime="application/pdf",
                          on_click="ignore", key=f"convo_pdf_{st.session_state.thread}",
                          help="Every question and reply in one PDF, equations typeset with LaTeX"
                          if export.AVAILABLE else f"PDF export needs pandoc + XeLaTeX: {export.INSTALL}")

if failure := st.session_state.pop("failed_turn", None):      # set by a failed turn just before its rerun
    st.error(no_images("That turn failed and was undone, so the conversation is unchanged. Your question is back in "
                       f"the box: press Enter to resend it.\n\n`{failure[:500]}`"))
if (restore := st.session_state.pop("restore_prompt", None)) is not None:
    st.session_state.chat_box = restore                         # before the chat box is drawn, so it shows

past_prompts = [(m.additional_kwargs or {}).get("typed", text_of(m))     # typed text, not image transcripts
                for m in messages if isinstance(m, HumanMessage)]
st.html(PROMPT_HISTORY_JS % _js_json(past_prompts), unsafe_allow_javascript=True)

def chat_turn(prompt: str, images: list, files: list, token: object, check_math: bool = False):
    """Run one turn in a worker thread, streaming its steps and reply; undo it if it fails or is stopped."""
    st.session_state.pending_prompt = prompt
    st.session_state.pending_turn_images = images            # Stop / failure gives them back for the resend
    st.session_state.pending_turn_files = files
    with st.chat_message("user"):
        st.markdown(to_streamlit_md(prompt))
        if images:
            st.image(images, width=320)
        if files:
            st.caption(_file_badges(files))
    with st.chat_message("assistant"):
        init_label = (
            "Generating illustration…" if (prompt or "").strip().lower().startswith("/imagine") else "Working…"
        )
        status = st.status(init_label, expanded=True)
        reply = st.empty()
        stop_slot = st.empty()
        stop_slot.button("⏹ Stop", key="stop", on_click=stop_and_edit,
                         help="Stop generating and put the prompt back in the box to edit")

        before = graph.get_state(config)
        pre_turn = before.config if before.created_at else None    # None -> brand-new thread
        stop, events = threading.Event(), queue.Queue()
        turn_graph = graph.copy({"checkpointer": StoppableSaver(saver, stop)})
        threading.Thread(
            target=run_in_background,
            daemon=True,
            args=(turn_graph, st.session_state.thread, prompt, images, files, stop, events, token, check_math),
        ).start()
        st.session_state.turn_started = True

        text, final, failed, last_draw = "", None, None, 0.0
        try:
            while final is None and failed is None:
                try:
                    kind, value = events.get(timeout=REDRAW_SECS)
                except queue.Empty:
                    kind, value = None, None
                if kind == "step":
                    node, step_status = value
                    mark = {"ok": "✓", "degraded": "⚠", "error": "✗"}[step_status]
                    status.write(f"{mark} {STEP_LABELS.get(node, node)}")
                    if node in REPLY_NODES or node == "imagine":
                        status.update(label="Done", state="complete", expanded=False)
                elif kind == "token":
                    if not text:
                        status.update(label="Writing…", expanded=False)
                    text = value
                elif kind == "done":
                    final = value
                elif kind == "error":
                    failed = value
                elif kind == "notice":                 # e.g. "Google is busy, retrying in 30 s..."
                    status.update(label=no_images(value), state="running", expanded=True)
                    status.write(no_images(f"\u23f3 {value}"))
                elif kind == "sources":                # what a researcher just found, as it finishes
                    if line := found_line(*value):
                        status.html(line)
                # an st.* call at least every REDRAW_SECS is what lets a Stop click interrupt this loop
                if kind is None or time.monotonic() - last_draw > REDRAW_SECS:
                    reply.markdown(to_streamlit_md(text) + " ▌")   # unfinished $..$ stays plain until closed
                    last_draw = time.monotonic()
        except BaseException:                # Stop click, another widget, or the tab was closed
            roll_back(stop, pre_turn, st.session_state.thread)
            release(st.session_state.thread, token)    # stopped: it can't save any more, so the next turn may start
            raise

        stop_slot.empty()
        if failed is not None:               # undo it like a Stop; show why, with the question back in the box
            roll_back(stop, pre_turn, st.session_state.thread)
            st.session_state.failed_turn = f"{type(failed).__name__}: {failed}"
            st.session_state.restore_prompt = prompt
            st.session_state.pending_images = images
            st.session_state.pending_files = files
            st.rerun()
        reply.markdown(to_streamlit_md(final))
        with saver.lock:                     # the turn is saved: its step-by-step history isn't needed any more
            conversations.prune(saver.conn, [st.session_state.thread])
    st.rerun()                               # redraw history + sidebar from the saved state


# ---------- attachments ----------
# '+' in the chat box opens the File Picker popover below (hovering '+' shows "Add attachments").
# Paste/drop onto the chat box also works, and 📷 Camera captures from the device camera.
# Attachments from a stopped/failed turn wait in pending_images / pending_files and go with the next question.
st.session_state.setdefault("cam_n", 0)
st.session_state.setdefault("picker_n", 0)
st.session_state.pending_images = [str(vp) for p in st.session_state.get("pending_images", [])
                                   if (vp := _in_uploads(p)) is not None]      # deleted with a conversation
st.session_state.pending_files = [f for f in st.session_state.get("pending_files", [])
                                  if isinstance(f, dict) and attachments._in_doc_dir(f.get("path", "")) is not None]
if bad := st.session_state.pop("image_error", None):
    st.error(no_images(f"Not attached: {bad}"))
cam_col, math_col, _ = st.columns([1.4, 2.2, 6.4], vertical_alignment="center")
with cam_col, st.popover("📷 Camera", type="tertiary", help="Take a photo with this device's camera"):
    photo = st.camera_input("Take a photo", key=f"cam_{st.session_state.cam_n}", label_visibility="collapsed")
with math_col:
    check_math_enabled = st.checkbox(
        "Check math",
        value=False,
        key="check_math_opt",
        help="Re-derive equations with SymPy in the hosted sandbox after this reply (adds ~1–2 min)",
    )

with st.popover("Add attachments", key="attach_popover"):
    st.markdown("**Add attachments**")
    st.caption(f"Allowed file types: {ALLOWED_TYPES_LABEL}")
    picked_files = st.file_uploader(
        "Allowed file types: " + ALLOWED_TYPES_LABEL,
        type=None,
        accept_multiple_files=True,
        max_upload_size=MAX_DOC_BYTES // (1024 * 1024),
        key=f"picker_{st.session_state.picker_n}",
        label_visibility="collapsed",
    )

if picked_files:
    errors = []
    cur_imgs = list(st.session_state.pending_images)
    cur_docs = list(st.session_state.pending_files)
    seen_doc_paths = {f["path"] for f in cur_docs}
    for uf in picked_files:
        try:
            kind, saved = save_any_upload(uf.getvalue(), uf.name)
            if kind == "file":
                if saved["path"] not in seen_doc_paths:
                    cur_docs.append(saved)
                    seen_doc_paths.add(saved["path"])
            elif saved not in cur_imgs:
                cur_imgs.append(saved)
        except ValueError as e:
            errors.append(str(e))
    st.session_state.pending_images = cur_imgs
    st.session_state.pending_files = cur_docs
    if errors:
        st.session_state.image_error = " | ".join(errors)
    st.session_state.picker_n += 1               # reset uploader so processed/rejected files don't re-trigger
    st.rerun()

send_pending_now = False
if photo or st.session_state.pending_images or st.session_state.pending_files:
    n_img = len(st.session_state.pending_images) + bool(photo)
    n_doc = len(st.session_state.pending_files)
    parts_lbl = []
    if n_img:
        parts_lbl.append(f"{n_img} image{'s' if n_img > 1 else ''}")
    if n_doc:
        parts_lbl.append(f"{n_doc} file{'s' if n_doc > 1 else ''}")
    left, mid, right = st.columns([9, 1, 1])
    left.caption(f"📎 {' and '.join(parts_lbl)} will be sent with your next question")
    if st.session_state.pending_images:
        left.image(st.session_state.pending_images, width=80)
    if st.session_state.pending_files:
        left.caption(_file_badges(st.session_state.pending_files))
    send_pending_now = mid.button("Send", key="send_pending", type="secondary",
                                  disabled=busy_here, help="Send attachments now (even without typing a question)")
    right.button("✕", key="drop_images", type="tertiary", help="Don't send these attachments",
                 on_click=discard_attachments)

def _save_submitted_files(uploaded_files, photo) -> tuple[list, list, list]:
    """Save files uploaded via chat_input and/or camera into pending lists. Returns (images, files, errors)."""
    new_images, new_files, errors = [], [], []
    for f in (uploaded_files or ()):
        try:
            kind, saved = save_any_upload(f.getvalue(), f.name)
            (new_files if kind == "file" else new_images).append(saved)
        except ValueError as e:
            errors.append(str(e))
    if photo and not errors:
        try:
            new_images.append(str(save_upload(photo.getvalue())))
        except ValueError as e:
            errors.append(str(e))
    images = list(st.session_state.pending_images) + [p for p in new_images if p not in st.session_state.pending_images]
    seen_paths = {f["path"] for f in st.session_state.pending_files}
    files = list(st.session_state.pending_files) + [f for f in new_files if f["path"] not in seen_paths]
    return images, files, errors


def _submit_prompt(prompt: str, uploaded_files=(), photo=None) -> None:
    """Single submit path used by typed prompts, pending-attachment Send, and reviewed voice-transcript Send."""
    prompt = (prompt or "").strip()
    images, files, errors = _save_submitted_files(uploaded_files, photo)
    if errors:
        st.session_state.pending_images = images
        st.session_state.pending_files = files
        st.session_state.image_error = " | ".join(errors)
        st.session_state.restore_prompt = prompt
        st.rerun()
    if not prompt and not images and not files:
        st.stop()
    if not prompt:
        if images and files:
            prompt = "Explain these attached files and images."
        elif files:
            prompt = ("Explain and summarise this attached document." if len(files) == 1
                      else "Explain and summarise these attached documents.")
        else:
            prompt = "Explain this image."
    if not images and not files and (note := memory.command(prompt)) is not None:  # /remember: stored, not a turn
        st.session_state.memory_note = note
        st.rerun()
    drop_attachments()                       # they go with this turn; Stop / failure puts them back
    thread, token = st.session_state.thread, object()
    with reg["lock"]:                        # one turn per conversation at a time, across tabs and sessions
        refused = thread in reg["threads"]
        if not refused:
            reg["threads"][thread] = token
            reg["idle"].clear()
    if refused:
        st.session_state.turn_refused = True
        st.session_state.restore_prompt = prompt
        st.session_state.pending_images = images
        st.session_state.pending_files = files
        st.rerun()
    st.session_state.turn_started = False
    try:
        chat_turn(prompt, images, files, token, check_math=bool(check_math_enabled))
    finally:                                 # the worker frees the conversation when the turn ends; if it never
        if not st.session_state.get("turn_started"):    # started, free it here
            release(thread, token)


if voice_err := st.session_state.pop("voice_error", None):
    st.warning(no_images(voice_err))

voice_send_now = False
voice_draft_text = ""
if "voice_draft" in st.session_state:
    with st.container(border=True):
        draft_n = int(st.session_state.get("voice_draft_n", 0))
        voice_draft_text = st.text_area(
            "Voice transcript: edit, then Send",
            value=str(st.session_state.get("voice_draft") or ""),
            key=f"voice_editor_{draft_n}",
            height=90,
            disabled=busy_here,
        )
        st.session_state["voice_draft"] = voice_draft_text
        v_send, v_disc, _ = st.columns([1.2, 1.4, 7.4])
        voice_send_now = v_send.button("Send", key="voice_send", type="primary", disabled=busy_here)
        if v_disc.button("Discard", key="voice_discard", type="secondary", disabled=busy_here):
            st.session_state.pop("voice_draft", None)
            st.session_state["voice_draft_n"] = draft_n + 1
            st.rerun()

voice_on = app_config.STT_ENABLED and stt.available()

# submit_mode="disable": no new message while a turn runs (Streamlit's default lets one start alongside it);
# ⏹ Stop is how a running turn is interrupted.
sent = st.chat_input(
    "Ask about an ML topic, or follow up on a brief",
    key="chat_box",
    accept_file="multiple",
    file_type=None,
    accept_audio=voice_on,
    audio_sample_rate=stt.TARGET_SAMPLE_RATE,
    submit_mode="disable",
)
if voice_on and stt.is_lab_run_active():
    st.caption("Lab run in progress, transcription may be slower.")
elif app_config.STT_ENABLED and not voice_on:
    st.caption(
        f"Voice input unavailable: install `faster-whisper` and run "
        f"`python -m ml_researcher.stt download --model {app_config.STT_MODEL}`."
    )
st.html(FOUND_SOURCES_CSS)
st.html(PLUS_PICKER_HTML, unsafe_allow_javascript=True)
if st.session_state.pop("focus_chat", False):
    st.html(FOCUS_CHAT_JS, unsafe_allow_javascript=True)

loading = load_libraries()
if sent:
    loading.set()                            # a question is waiting: don't hold the loading back

if sent and getattr(sent, "audio", None) is not None:
    # Save any files attached alongside the voice clip into pending_images / pending_files
    if sent.files or photo:
        imgs_v, files_v, errs_v = _save_submitted_files(sent.files, photo)
        st.session_state.pending_images = imgs_v
        st.session_state.pending_files = files_v
        if photo and not errs_v:
            st.session_state.cam_n += 1
        if errs_v:
            st.session_state.image_error = " | ".join(errs_v)
    audio_bytes = sent.audio.getvalue()
    typed_with_audio = sent.text or ""
    del sent
    with st.spinner("Transcribing audio locally…"):
        stt.handle_voice_input(audio_bytes, typed_with_audio, st.session_state)
    del audio_bytes
    st.rerun()
elif voice_send_now:
    prompt_to_send = voice_draft_text.strip()
    st.session_state.pop("voice_draft", None)
    st.session_state["voice_draft_n"] = int(st.session_state.get("voice_draft_n", 0)) + 1
    _submit_prompt(prompt_to_send, photo=photo)
elif sent or send_pending_now:
    prompt = ((sent.text or "") if sent else (st.session_state.get("chat_box") or "")).strip()
    _submit_prompt(prompt, uploaded_files=(sent.files if sent else ()), photo=photo)
