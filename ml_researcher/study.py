"""Spaced repetition over the briefs' Self-test questions.

Every study brief ends with "## Self-test" (three numbered questions). sync() collects them from all saved
conversations (no model calls) into ~/.ml_researcher/study.sqlite; the Review page asks the ones that are due.
You grade yourself (Again / Hard / Good / Easy) and SM-2 schedules the next review: a question you get wrong
comes back in 10 minutes, one you know drifts out to days, then weeks.

"Show answer" / "Check my answer" write a model answer from the question's own brief (one model call the first
time; the answer is stored, so it is never paid for twice). Checking your answer is one more call.
"""
import hashlib
import html
import re
import sqlite3
import threading
import time
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import DATA_DIR, SQLITE_TIMEOUT_S, private_dir
from .config import concurrent_pragmas as _concurrent_pragmas
from .llm import text_of
from .prompts import prompt

DB = DATA_DIR / "study.sqlite"
DAY = 86400
AGAIN_SECS = 600                     # a forgotten card comes back after 10 minutes
GRADES = {"again": 0, "hard": 3, "good": 4, "easy": 5}
_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

_SECTION = re.compile(r"^##\s*Self[- ]test\s*$(.*?)(?=^##\s|\Z)", re.M | re.S | re.I)
_ITEM = re.compile(r"^\s*(\d+)[.)]\s+", re.M)


def connect(path=None) -> sqlite3.Connection:
    global _conn
    with _lock:
        if path is not None or _conn is None:
            if path is None:
                private_dir(DB.parent)
            conn = sqlite3.connect(str(path or DB), check_same_thread=False, timeout=SQLITE_TIMEOUT_S)
            _concurrent_pragmas(conn)            # background agent workers write here too
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS briefs (hash TEXT PRIMARY KEY, thread_id TEXT, topic TEXT, text TEXT);
                CREATE TABLE IF NOT EXISTS cards (
                    id TEXT PRIMARY KEY, brief TEXT, thread_id TEXT, question TEXT, answer TEXT,
                    created REAL, due REAL, interval REAL DEFAULT 0, ease REAL DEFAULT 2.5,
                    reps INTEGER DEFAULT 0, lapses INTEGER DEFAULT 0, last_grade TEXT, suspended INTEGER DEFAULT 0,
                    kind TEXT DEFAULT 'self_test', category TEXT DEFAULT '', source_ref TEXT DEFAULT '');
                CREATE INDEX IF NOT EXISTS cards_due ON cards (suspended, due);""")
            # Lightweight in-place schema migration for existing study.sqlite databases
            cols = {r[1] for r in conn.execute("PRAGMA table_info(cards)").fetchall()}
            if "kind" not in cols:
                conn.execute("ALTER TABLE cards ADD COLUMN kind TEXT DEFAULT 'self_test'")
            if "category" not in cols:
                conn.execute("ALTER TABLE cards ADD COLUMN category TEXT DEFAULT ''")
            if "source_ref" not in cols:
                conn.execute("ALTER TABLE cards ADD COLUMN source_ref TEXT DEFAULT ''")
            # One-time backfill (schema version 1) of Flashcard Maker cards stored before the `kind` column existed.
            # Running it on every connect turned Self-test cards into flashcards as soon as "Show answer" stored an
            # answer; it also only touches cards whose brief has no Self-test section (agent reports with
            # "## Self-test" and normal conversations named agent-* keep their Self-test cards).
            if conn.execute("PRAGMA user_version").fetchone()[0] < 1:
                conn.execute(
                    "UPDATE cards SET kind = 'flashcard' "
                    "WHERE COALESCE(kind, 'self_test') = 'self_test' "
                    "AND thread_id LIKE 'agent-%' AND answer IS NOT NULL AND answer != '' "
                    "AND brief IN (SELECT hash FROM briefs WHERE COALESCE(text, '') NOT LIKE '%## Self-test%')"
                )
                conn.execute("PRAGMA user_version = 1")
            conn.commit()
            if path is not None:
                return conn
            _conn = conn
        return _conn


def questions(brief: str) -> list:
    """The numbered questions of a brief's Self-test section ([] if it has none)."""
    m = _SECTION.search(brief or "")
    if not m:
        return []
    body = m[1]
    starts = list(_ITEM.finditer(body))
    out = []
    for i, s in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(body)
        q = body[s.end():end].strip()
        if len(q) > 10:
            out.append(q)
    return out


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def add_brief(conn, thread_id: str, topic: str, brief: str) -> int:
    """Store a brief's questions as new cards (due now). Returns how many were new."""
    qs = questions(brief)
    if not qs:
        return 0
    bh, now, new = _hash(brief), time.time(), 0
    with _lock:
        conn.execute("INSERT OR IGNORE INTO briefs VALUES (?, ?, ?, ?)", (bh, thread_id, topic, brief))
        for q in qs:
            new += conn.execute("INSERT OR IGNORE INTO cards (id, brief, thread_id, question, created, due) "
                                "VALUES (?, ?, ?, ?, ?, ?)", (_hash(q), bh, thread_id, q, now, now)).rowcount
        conn.commit()
    return new


def add_flashcards(
    conn,
    thread_id: str,
    topic: str,
    flashcards: list[dict],
    source_text: str = "",
) -> int:
    """Insert pre-answered flashcards [{'question', 'answer', 'category', 'source_ref'}] into study.sqlite
    (due immediately). Because answers are pre-filled, 'Show answer' on Review costs zero extra model calls.
    Returns the number of newly added cards."""
    cleaned = []
    for c in flashcards or []:
        if not isinstance(c, dict):
            continue
        q = str(c.get("question") or "").strip()
        a = str(c.get("answer") or "").strip()
        cat = str(c.get("category") or "").strip()
        ref = str(c.get("source_ref") or "").strip()
        if len(q) > 5 and a:
            cleaned.append((q, a, cat, ref))
    if not cleaned:
        return 0
    brief_body = source_text.strip() or "\n\n".join(f"Q: {q}\nA: {a}" for q, a, _, _ in cleaned)
    bh, now, new = _hash(f"{thread_id}:{brief_body}"), time.time(), 0
    with _lock:
        conn.execute("INSERT OR IGNORE INTO briefs VALUES (?, ?, ?, ?)", (bh, thread_id, topic, brief_body))
        for q, a, cat, ref in cleaned:
            new += conn.execute(
                "INSERT OR IGNORE INTO cards "
                "(id, brief, thread_id, question, answer, created, due, kind, category, source_ref) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'flashcard', ?, ?)",
                (_hash(q), bh, thread_id, q, a, now, now, cat, ref),
            ).rowcount
        conn.commit()
    return new


_DISPLAY_DOLLAR = re.compile(r"\$\$(.+?)\$\$", re.S)
# Inline math the pandoc way: the opening $ is followed by a non-space, the closing $ follows a non-space and is
# not followed by a digit, so currency ("$5 and $10", "$5-$10") stays text instead of turning into math.
_INLINE_DOLLAR = re.compile(r"(?<![\\$])\$(?=\S)([^\n$]+?)(?<=\S)(?<!\\)\$(?!\d)")


def _anki_math(text: str) -> str:
    """Anki-ready HTML field: <, > and & escaped (Anki fields are HTML, so "List<int>" or "<|endoftext|>" would
    otherwise vanish as tags; MathJax reads the decoded text, so math works too), $...$ / $$...$$ converted to
    MathJax \\(...\\) / \\[...\\], and tabs/newlines made safe for TSV."""
    s = html.escape(text or "", quote=False)
    s = _DISPLAY_DOLLAR.sub(lambda m: f"\\[{m[1].strip()}\\]", s)
    s = _INLINE_DOLLAR.sub(lambda m: f"\\({m[1].strip()}\\)", s)
    return s.replace("\t", "    ").replace("\r\n", "\n").replace("\n", "<br>").strip()


def to_anki_tsv(flashcards: list[dict], tag: str = "ml-researcher") -> str:
    """Export flashcards as an Anki-importable TSV (Front<TAB>Back<TAB>Tags) with MathJax delimiters."""
    safe_tag = re.sub(r"[^\w-]+", "_", (tag or "ml-researcher").strip()).strip("_") or "ml-researcher"
    lines = []
    for c in flashcards or []:
        if not isinstance(c, dict):
            continue
        q = _anki_math(str(c.get("question") or ""))
        a = _anki_math(str(c.get("answer") or ""))
        if not q or not a:
            continue
        cat = re.sub(r"[^\w-]+", "_", str(c.get("category") or "").strip()).strip("_")
        tags = f"{safe_tag} {cat}".strip() if cat else safe_tag
        lines.append(f"{q}\t{a}\t{tags}")
    return "\n".join(lines) + ("\n" if lines else "")


def sync(conn, graph, thread_ids) -> int:
    """Collect Self-test questions from every brief in these conversations (all replies, not just the latest).
    Local reads only. Returns how many new cards were added."""
    new = 0
    for t in thread_ids:
        values = graph.get_state({"configurable": {"thread_id": t}}).values
        for m in values.get("messages", []):
            if isinstance(m, AIMessage) and "Self-test" in (txt := text_of(m)):
                new += add_brief(conn, t, values.get("topic") or t, txt)
    return new


def forget_thread(conn, thread_id: str) -> None:
    with _lock:
        conn.execute("DELETE FROM cards WHERE thread_id = ?", (thread_id,))
        conn.execute("DELETE FROM briefs WHERE thread_id = ?", (thread_id,))
        conn.commit()


_CARD_COLS = (
    "id", "brief", "thread_id", "question", "answer", "created", "due", "interval", "ease", "reps",
    "lapses", "last_grade", "suspended", "kind", "category", "source_ref",
)
_CARD_SELECT = ", ".join(_CARD_COLS)


def _card(row) -> dict:
    d = dict(zip(_CARD_COLS, row, strict=True))
    d["kind"] = d.get("kind") or "self_test"
    d["category"] = d.get("category") or ""
    d["source_ref"] = d.get("source_ref") or ""
    return d


def _where(thread_id: str | None = None, kind: str | None = None, include_suspended: bool = False) -> tuple[str, list]:
    clauses, params = [], []
    if not include_suspended:
        clauses.append("suspended = 0")
    if thread_id:
        clauses.append("thread_id = ?")
        params.append(thread_id)
    if kind in ("flashcard", "self_test"):
        clauses.append("COALESCE(kind, 'self_test') = ?")
        params.append(kind)
    return (" AND ".join(clauses) if clauses else "1=1"), params


def due(
    conn,
    now: float | None = None,
    limit: int = 50,
    thread_id: str | None = None,
    kind: str | None = None,
) -> list:
    """Cards due now, the most overdue first (optionally filtered by deck thread_id and/or kind)."""
    where_sql, params = _where(thread_id=thread_id, kind=kind)
    with _lock:
        rows = conn.execute(
            f"SELECT {_CARD_SELECT} FROM cards WHERE {where_sql} AND due <= ? ORDER BY due LIMIT ?",
            (*params, now or time.time(), limit),
        ).fetchall()
    return [_card(r) for r in rows]


def stats(
    conn,
    now: float | None = None,
    thread_id: str | None = None,
    kind: str | None = None,
) -> dict:
    now = now or time.time()
    where_sql, params = _where(thread_id=thread_id, kind=kind)
    with _lock:
        total, due_now, learned, tomorrow = conn.execute(
            f"SELECT COUNT(*), SUM(due <= ?), SUM(reps >= 2), SUM(due > ? AND due <= ?) "
            f"FROM cards WHERE {where_sql}",
            (now, now, now + DAY, *params),
        ).fetchone()
        fc_total, fc_due = conn.execute(
            "SELECT COUNT(*), SUM(due <= ?) FROM cards "
            "WHERE suspended = 0 AND COALESCE(kind, 'self_test') = 'flashcard'",
            (now,),
        ).fetchone()
    return {
        "total": total or 0,
        "due": due_now or 0,
        "learned": learned or 0,
        "tomorrow": tomorrow or 0,
        "flashcards_total": fc_total or 0,
        "flashcards_due": fc_due or 0,
    }


def decks(conn, now: float | None = None, kind: str | None = None) -> list[dict]:
    """List decks (grouped by thread_id) with topic, card counts, due counts, and kind; flashcards newest first."""
    now = now or time.time()
    where_sql, params = _where(kind=kind)
    c_where = (
        where_sql.replace("suspended", "c.suspended")
        .replace("thread_id", "c.thread_id")
        .replace("COALESCE(kind", "COALESCE(c.kind")
    )
    with _lock:
        rows = conn.execute(
            f"""
            SELECT c.thread_id,
                   COALESCE(MAX(b.topic), c.thread_id) AS topic,
                   MAX(CASE WHEN COALESCE(c.kind, 'self_test') = 'flashcard' THEN 1 ELSE 0 END) AS has_fc,
                   COUNT(*) AS total,
                   SUM(c.due <= ?) AS due_now,
                   SUM(c.reps >= 2) AS learned,
                   MAX(c.created) AS latest
            FROM cards c
            LEFT JOIN briefs b ON b.hash = c.brief
            WHERE {c_where}
            GROUP BY c.thread_id
            ORDER BY has_fc DESC, latest DESC
            """,
            (now, *params),
        ).fetchall()
    return [
        {
            "thread_id": r[0],
            "topic": r[1] or r[0],
            "kind": "flashcard" if r[2] else "self_test",
            "total": r[3] or 0,
            "due": r[4] or 0,
            "learned": r[5] or 0,
            "latest": r[6] or 0.0,
        }
        for r in rows
    ]


def list_cards(
    conn,
    thread_id: str | None = None,
    kind: str | None = None,
    search: str = "",
    include_suspended: bool = False,
    limit: int = 200,
) -> list[dict]:
    """Browse all cards (newest first), optionally filtered by deck, kind, and keyword search."""
    where_sql, params = _where(thread_id=thread_id, kind=kind, include_suspended=include_suspended)
    q = (search or "").strip().lower()
    if q:
        where_sql += (
            " AND (LOWER(question) LIKE ? OR LOWER(COALESCE(answer, '')) LIKE ?"
            " OR LOWER(COALESCE(source_ref, '')) LIKE ?)"
        )
        pat = f"%{q}%"
        params.extend([pat, pat, pat])
    with _lock:
        rows = conn.execute(
            f"SELECT {_CARD_SELECT} FROM cards WHERE {where_sql} ORDER BY created DESC, id ASC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return [_card(r) for r in rows]


def weak_cards(conn, limit: int = 8, search: str = "", only_struggling: bool = False) -> list[dict]:
    """Cards the user struggles with most: highest lapses, lowest ease, then most overdue.
    only_struggling: just cards with real evidence of difficulty (a lapse, ease below the 2.5 start, or a last
    grade of again/hard), so never-reviewed cards aren't mistaken for weak spots."""
    where_sql, params = _where()
    if only_struggling:
        where_sql += " AND (lapses > 0 OR ease < 2.5 OR last_grade IN ('again', 'hard'))"
    q = (search or "").strip().lower()
    if q:
        where_sql += (
            " AND (LOWER(question) LIKE ? OR LOWER(COALESCE(answer, '')) LIKE ?"
            " OR LOWER(COALESCE(source_ref, '')) LIKE ? OR LOWER(thread_id) LIKE ?)"
        )
        pat = f"%{q}%"
        params.extend([pat, pat, pat, pat])
    with _lock:
        rows = conn.execute(
            f"SELECT {_CARD_SELECT} FROM cards WHERE {where_sql} "
            "ORDER BY lapses DESC, ease ASC, reps ASC, due ASC LIMIT ?",
            (*params, limit),
        ).fetchall()
    return [_card(r) for r in rows]


def schedule(card: dict, grade: str, now: float | None = None) -> dict:
    """SM-2: the card's next interval (days), ease and due time after a self-grade."""
    now, q = now or time.time(), GRADES[grade]
    ease, reps, interval, lapses = card["ease"], card["reps"], card["interval"], card["lapses"]
    if q < 3:                                            # again: relearn from the start
        reps, interval, lapses = 0, 0, lapses + 1
        due_at = now + AGAIN_SECS
    else:
        reps += 1
        if reps == 1:
            interval = 1 if q < 5 else 3
        elif reps == 2:
            interval = 3 if q == 3 else 6
        else:
            interval = max(1, interval * (1.2 if q == 3 else ease) * (1.3 if q == 5 else 1))
        due_at = now + interval * DAY
    ease = max(1.3, ease + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    return {**card, "ease": round(ease, 3), "reps": reps, "interval": round(interval, 2), "lapses": lapses,
            "due": due_at, "last_grade": grade}


def grade(conn, card_id: str, grade_name: str) -> dict | None:
    """Apply a self-grade; None if the card no longer exists (e.g. its conversation was forgotten in another tab)."""
    with _lock:
        row = conn.execute(f"SELECT {_CARD_SELECT} FROM cards WHERE id = ?", (card_id,)).fetchone()
        if row is None:
            return None
        card = schedule(_card(row), grade_name)
        conn.execute("UPDATE cards SET ease=?, reps=?, interval=?, lapses=?, due=?, last_grade=? WHERE id=?",
                     (card["ease"], card["reps"], card["interval"], card["lapses"], card["due"], grade_name, card_id))
        conn.commit()
    return card


def suspend(conn, card_id: str) -> None:
    with _lock:
        conn.execute("UPDATE cards SET suspended = 1 WHERE id = ?", (card_id,))
        conn.commit()


def brief_of(conn, card: dict) -> dict:
    with _lock:
        row = conn.execute("SELECT thread_id, topic, text FROM briefs WHERE hash = ?", (card["brief"],)).fetchone()
    return {"thread_id": row[0], "topic": row[1], "text": row[2]} if row else {"thread_id": "", "topic": "", "text": ""}


# ---------- model answers and answer checks (on click only) ----------

class Check(BaseModel):
    verdict: Literal["correct", "partly correct", "incorrect"]
    feedback: str = Field(description="2-4 sentences: what was right, what was missing or wrong")
    suggested_grade: Literal["again", "hard", "good", "easy"]


def model_answer(conn, card: dict, llm=None) -> str:
    """The reference answer, written once from the card's brief and stored."""
    if card.get("answer"):
        return card["answer"]
    from .llm import FAST_LLM
    brief = brief_of(conn, card)["text"]
    answer = text_of((llm or FAST_LLM).invoke([SystemMessage(prompt("STUDY_ANSWER")),
                                               HumanMessage(f"<brief>\n{brief}\n</brief>\n\nQuestion: "
                                                            f"{card['question']}")])).strip()
    with _lock:
        conn.execute("UPDATE cards SET answer = ? WHERE id = ?", (answer, card["id"]))
        conn.commit()
    card["answer"] = answer
    return answer


def check_answer(conn, card: dict, attempt: str, llm=None) -> dict:
    from .llm import FAST_LLM, structured
    reference = model_answer(conn, card, llm)
    judge = structured(llm or FAST_LLM, Check)
    out = judge.invoke([SystemMessage(prompt("STUDY_CHECK")),
                        HumanMessage(f"Question: {card['question']}\n\n<reference>\n{reference}\n</reference>\n\n"
                                     f"<student_answer>\n{attempt}\n</student_answer>")])
    return out.model_dump()
