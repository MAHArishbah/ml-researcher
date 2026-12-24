"""Terminal chat with persistent threads:  python -m ml_researcher.chat --thread flow-matching"""
import argparse
import shlex
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from . import memory, pdfworker
from .attachments import DOC_TYPES, is_document_name
from .config import CHECKPOINT_DB, SQLITE_TIMEOUT_S, concurrent_pragmas, private_dir
from .graph import build_graph
from .logging_config import setup_logging
from .readers import to_wsl_path
from .runner import run_turn


def parse_file_command(text: str) -> tuple[str, list]:
    """Extract leading `/file <path>` or `/attach <path>` arguments in terminal chat.
    Returns (remaining_prompt, [resolved_Path, ...]); raises ValueError if a path is missing or unsupported."""
    rest = text.strip()
    low = rest.lower()
    if low in ("/file", "/attach"):
        raise ValueError("usage: /file <path-to-pdf-docx-pptx> [your question]")
    if not low.startswith(("/file ", "/attach ")):
        return text, []
    tokens = shlex.split(rest)
    files = []
    i = 0
    while i < len(tokens) and tokens[i].lower() in ("/file", "/attach"):
        if i + 1 >= len(tokens):
            raise ValueError("usage: /file <path-to-pdf-docx-pptx> [your question]")
        p = to_wsl_path(tokens[i + 1])
        if not p.is_file():
            raise ValueError(f"file not found: {p}")
        if not is_document_name(p.name):
            raise ValueError(f"unsupported document type '{p.suffix}' (supported: {', '.join(DOC_TYPES)})")
        files.append(p)
        i += 2
    prompt = " ".join(tokens[i:]).strip() or "Explain and summarise this attached document."
    return prompt, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thread", default="default", help="conversation id; reuse it to continue later")
    args = ap.parse_args()
    setup_logging(app="chat")
    pdfworker.use()                              # a PDF that never ends or crashes the reader fails alone

    private_dir(CHECKPOINT_DB.parent)
    conn = concurrent_pragmas(sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False, timeout=SQLITE_TIMEOUT_S))
    graph = build_graph(checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": args.thread}}
    print(f"thread '{args.thread}'  |  commands: /file <path> <q>  /state  /graph  /remember <fact>  /quit")
    try:
        while True:
            try:
                text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text == "/quit":
                break
            if text == "/graph":
                print(graph.get_graph().draw_mermaid())
                continue
            if text == "/state":
                vals = graph.get_state(config).values
                print({k: (v if k in ("route", "topic", "search_plan") else f"<{len(str(v))} chars>")
                    for k, v in vals.items()})
                continue
            try:
                prompt_text, attached_files = parse_file_command(text)
            except ValueError as e:
                print(f"  error: {e}")
                continue
            if not attached_files and (note := memory.command(text)) is not None:  # /remember: stored, not a turn
                print(f"  {note}")
                continue
            printed, shown = 0, ""

            def on_token(so_far: str):
                nonlocal printed, shown
                if not so_far.startswith(shown):          # a retried reply call: the text starts over
                    print("\n  (retried: the reply starts over)")
                    printed = 0
                if not printed:
                    print("\nassistant>")
                print(so_far[printed:], end="", flush=True)   # print only the new part
                printed, shown = len(so_far), so_far

            try:
                run_turn(graph, args.thread, prompt_text,
                         on_step=lambda node, status: print(f"  {'✓' if status == 'ok' else '⚠'} {node}"),
                         on_token=on_token,
                         on_notice=lambda message: print(f"  \u23f3 {message}"),
                         files=attached_files)
                print()
            except KeyboardInterrupt:
                print("\n  (stopped)")
            except Exception as e:
                print(f"\n  error: {e}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
