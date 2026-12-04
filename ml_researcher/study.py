"""Spaced repetition over the briefs' Self-test questions.

Every study brief ends with "## Self-test" (three numbered questions). sync() collects them from all saved
conversations (no model calls) into ~/.ml_researcher/study.sqlite; the Review page asks the ones that are due.
You grade yourself (Again / Hard / Good / Easy) and SM-2 schedules the next review: a question you get wrong
comes back in 10 minutes, one you know drifts out to days, then weeks.

"Show answer" / "Check my answer" write a model answer from the question's own brief (one model call the first
time; the answer is stored, so it is never paid for twice). Checking your answer is one more call.
"""
import hashlib
import re
import sqlite3
import threading
import time
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import DATA_DIR, private_dir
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
            conn = sqlite3.connect(str(path or DB), check_same_thread=False)
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS briefs (hash TEXT PRIMARY KEY, thread_id TEXT, topic TEXT, text TEXT);
                CREATE TABLE IF NOT EXISTS cards (
                    id TEXT PRIMARY KEY, brief TEXT, thread_id TEXT, question TEXT, answer TEXT,
                    created REAL, due REAL, interval REAL DEFAULT 0, ease REAL DEFAULT 2.5,
                    reps INTEGER DEFAULT 0, lapses INTEGER DEFAULT 0, last_grade TEXT, suspended INTEGER DEFAULT 0);
                CREATE INDEX IF NOT EXISTS cards_due ON cards (suspended, due);""")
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


def _card(row) -> dict:
    keys = ("id", "brief", "thread_id", "question", "answer", "created", "due", "interval", "ease", "reps",
            "lapses", "last_grade", "suspended")
    return dict(zip(keys, row, strict=True))


def due(conn, now: float | None = None, limit: int = 50) -> list:
    """Cards due now, the most overdue first."""
    with _lock:
        rows = conn.execute("SELECT * FROM cards WHERE suspended = 0 AND due <= ? ORDER BY due LIMIT ?",
                            (now or time.time(), limit)).fetchall()
    return [_card(r) for r in rows]


def stats(conn, now: float | None = None) -> dict:
    now = now or time.time()
    with _lock:
        total, due_now, learned, tomorrow = conn.execute(
            "SELECT COUNT(*), SUM(due <= ?), SUM(reps >= 2), SUM(due > ? AND due <= ?) FROM cards WHERE suspended = 0",
            (now, now, now + DAY)).fetchone()
    return {"total": total or 0, "due": due_now or 0, "learned": learned or 0, "tomorrow": tomorrow or 0}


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


def grade(conn, card_id: str, grade_name: str) -> dict:
    with _lock:
        row = conn.execute("SELECT * FROM cards WHERE id = ?", (card_id,)).fetchone()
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
