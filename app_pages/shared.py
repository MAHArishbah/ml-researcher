"""Resources shared by the app's pages (one per app process, not per page): the conversation store + graph."""
import sqlite3
import threading

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher.config import CHECKPOINT_DB, private_dir
from ml_researcher.graph import build_graph


@st.cache_resource
def backend():
    """One SQLite saver + compiled graph shared by all browser sessions and pages."""
    private_dir(CHECKPOINT_DB.parent)
    saver = SqliteSaver(sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False))
    saver.lock = threading.RLock()           # re-entrant: StoppableSaver holds it around super().put
    return saver, build_graph(checkpointer=saver)


def list_threads(saver) -> list:
    """Thread ids, most recently used first (checkpoint ids are time-ordered)."""
    try:
        with saver.lock:
            rows = saver.conn.execute("SELECT thread_id FROM checkpoints GROUP BY thread_id "
                                      "ORDER BY MAX(checkpoint_id) DESC").fetchall()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:        # table not created before the first message
        return []
