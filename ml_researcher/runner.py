"""Run one chat turn through the graph with streaming + telemetry.

Logs one "step" event per graph node and one "request" event per turn, with:
latency, TTFT (time to first reply token), TPOT (time per output token after the first),
token usage, route, turn number and status / error_code.
"""
import logging
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from . import memory, sources
from .config import LOG_PROMPTS, MAIN_MODEL, MEMORY_AUTO, RESEARCHER_MODEL
from .llm import text_of

log = logging.getLogger("ml_researcher.requests")
REPLY_NODES = {"synthesizer", "answer"}             # only these nodes' tokens are the visible reply


class TurnCancelled(Exception):
    """Raised inside a turn once its should_stop() returns True."""


def _chunk_text(chunk) -> str:
    t = chunk.text
    return t if isinstance(t, str) else t()


def _error_code(e: Exception) -> str:
    code = getattr(e, "code", None)                  # google.genai APIError -> HTTP status
    return str(code) if isinstance(code, int) else type(e).__name__


def _ms(seconds: float | None) -> int | None:
    return None if seconds is None else round(seconds * 1000)


def sources_found(result: dict) -> dict:
    """What a finished researcher / follow-up found: links its tools returned and the user's own files it read."""
    links = list(dict.fromkeys(u for u in result.get("allowed_urls") or [] if isinstance(u, str)))
    files = list(dict.fromkeys(
        f"{h.get('rel_path') or h.get('name')} :: {h['symbol']}" if h.get("symbol") else h.get("name", "")
        for h in result.get("source_hits") or [] if isinstance(h, dict)))
    return {"links": links, "files": [f for f in files if f]} if links or files else {}



def _save_trace(graph, cfg: dict, steps: list, by_node: list, file_metas: list, ids: dict) -> None:
    """Attach the Sources & Research Trace to the turn's saved reply. Best effort: the reply is already streamed and
    checkpointed, so a failure here (e.g. "database is locked" while a background agent writes the same checkpoint
    file) only costs the trace panel and is logged as a warning, never reported as a failed turn."""
    try:
        cur_vals = graph.get_state(cfg).values
        msgs = cur_vals.get("messages") or []
        if not (msgs and isinstance(msgs[-1], AIMessage) and getattr(msgs[-1], "id", None)):
            return
        last_ai = msgs[-1]
        trace = sources.build_turn_trace(steps=steps, by_node=by_node, state_values=cur_vals,
                                         attached_files=file_metas, reply_text=text_of(last_ai))
        updated_ai = AIMessage(
            content=last_ai.content,
            id=last_ai.id,
            additional_kwargs={**(getattr(last_ai, "additional_kwargs", None) or {}), "trace": trace},
        )
        graph.update_state(cfg, {"messages": [updated_ai]})
    except Exception as e:
        log.warning("could not save the turn trace: %s: %s", type(e).__name__, str(e)[:200],
                    extra={"json_fields": {"event": "trace_save_failed", **ids, "error": str(e)[:300]}})

def run_turn(graph, thread_id: str, prompt: str,
             on_step: Callable[[str, str], None] | None = None,
             on_token: Callable[[str], None] | None = None,
             should_stop: Callable[[], bool] | None = None,
             on_notice: Callable[[str], None] | None = None,
             images: list | None = None,
             on_sources: Callable[[str, dict], None] | None = None,
             files: list | None = None,
             check_math: bool | None = None,
             on_route: Callable[[str], None] | None = None) -> str:
    """Stream one turn. on_step(node, status) after each node; on_token(text_so_far) per reply chunk.
    should_stop() is polled on every stream event; True aborts the turn with TurnCancelled.
    on_notice(message) receives status messages from inside the graph (e.g. "Google is busy, retrying in 30 s").
    on_sources(node, {"links": [...], "files": [...]}) as each researcher finishes: the links and own files it found.
    on_route(route) as soon as the router has decided, before the planner starts.
    images: paths of images attached to the question (vision.save_upload). The graph is text-only, so each is
    turned into a transcript by the vision model and appended to the question; the message keeps the paths and
    the typed text in additional_kwargs ("images", "typed") so the UI can show them.
    Returns the final reply text; re-raises any error after logging it."""
    ids = {"request_id": uuid.uuid4().hex[:12], "thread_id": thread_id}
    cfg = {"configurable": ids}                      # request_id also reaches the per-tool-call log lines
    t0 = time.monotonic()
    started, steps, by_node = {}, [], []
    text, t_first, t_last, reply_run = "", None, None, None
    reply_tokens, usage = 0, {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
                                "reasoning_tokens": 0}
    status, error_code, error = "ok", None, None
    images, raw_files, typed = [str(p) for p in images or []], list(files or []), prompt
    file_metas = []

    # Explicit-only `/imagine <description>` at the START of the user's literal typed text, handled
    # BEFORE the router: zero router/planner/research/attachment calls.
    if (typed or "").lstrip().lower().startswith("/imagine"):
        from . import imagegen
        if imagegen.IMAGINE_CMD.match(typed or ""):
            desc = imagegen.parse_imagine(typed)
            ai_extra: dict = {}
            step_status = "ok"
            step_t0 = time.monotonic()
            att_note = (
                "\n\n*(Note: `/imagine` is text-to-image only, so attached files/images were not sent.)*"
                if (images or raw_files) else ""
            )
            try:
                if should_stop and should_stop():
                    raise TurnCancelled()
                if desc is None:
                    reply_text = (
                        "Provide a description after `/imagine` (for example: `/imagine a diagram of attention`)."
                    )
                    step_status = "degraded"
                else:
                    if on_notice:
                        on_notice("Generating illustration…")
                    try:
                        res = imagegen.generate(
                            desc,
                            should_stop=should_stop,
                            request_id=ids["request_id"],
                            thread_id=thread_id,
                        )
                        from .render import plain as _plain_escape
                        cap_txt = f"\n\n{_plain_escape(res['caption'])}" if res.get("caption") else ""
                        reply_text = (
                            f"AI-generated illustration (model: {_plain_escape(res['model'])}){cap_txt}{att_note}"
                        )
                        ai_extra = {"generated_images": [res["path"]]}
                    except imagegen.ImageGenCancelled:
                        raise TurnCancelled() from None
                    except imagegen.ImageGenError as e:
                        from .render import plain as _plain_escape
                        reply_text = _plain_escape(str(e)) + att_note
                        step_status = "degraded"
            except TurnCancelled:
                latency = time.monotonic() - t0
                log.info("request cancelled imagine %sms", _ms(latency), extra={"json_fields": {
                    **ids, "event": "request", "status": "cancelled", "route": "imagine",
                    "latency_ms": _ms(latency), "tool_calls": 0, "images": 0, "files": 0,
                }})
                raise
            step = {"node": "imagine", "status": step_status, "duration_ms": _ms(time.monotonic() - step_t0)}
            steps.append(step)
            if on_token:
                on_token(reply_text)
            if on_step:
                on_step("imagine", step_status)
            if hasattr(graph, "update_state"):
                human_msg = HumanMessage(typed, additional_kwargs={"typed": typed})
                ai_msg = AIMessage(content=reply_text, additional_kwargs=ai_extra)
                upd_kw = {"as_node": "math_check"} if "math_check" in getattr(graph, "nodes", ()) else {}
                graph.update_state(cfg, {"messages": [human_msg, ai_msg], "route": "imagine"}, **upd_kw)
            latency = time.monotonic() - t0
            values = graph.get_state(cfg).values if hasattr(graph, "get_state") else {}
            turn = sum(isinstance(m, HumanMessage) for m in values.get("messages", []))
            fields = {**ids, "event": "request", "status": "ok", "error_code": None, "error": None,
                      "route": "imagine", "turn": turn,
                      "main_model": MAIN_MODEL.split(":", 1)[-1],
                      "researcher_model": RESEARCHER_MODEL.split(":", 1)[-1],
                      "tool_calls": 0, "tool_call_counts": {},
                      "latency_ms": _ms(latency), "ttft_ms": _ms(latency), "tpot_ms": None,
                      "reply_tokens": 0, **usage,
                      "steps": len(steps), "step_errors": sum(s["status"] != "ok" for s in steps),
                      "prompt_chars": len(typed), "reply_chars": len(reply_text),
                      "images": 0, "files": 0}
            if LOG_PROMPTS:
                fields["prompt"] = typed[:500]
            log.info("request ok imagine %sms", fields["latency_ms"], extra={"json_fields": fields})
            return reply_text

    try:
        parts = []
        if images:
            from .vision import describe_image
            if on_notice:
                on_notice("Reading the attached image…")
            for i, path in enumerate(images, 1):
                started_at = time.monotonic()
                parts.append(f"\n\n<attached_image n={i}>\n{describe_image(path)}\n</attached_image>")
                log.info("step vision ok", extra={"json_fields": {
                    **ids, "event": "step", "node": "vision", "status": "ok",
                    "duration_ms": _ms(time.monotonic() - started_at)}})
                if on_step:
                    on_step("vision", "ok")
                if should_stop and should_stop():
                    raise TurnCancelled()
        if raw_files:
            from .attachments import prepare_document_block
            from .graph import _condense
            if on_notice:
                on_notice("Reading the attached file…" if len(raw_files) == 1 else "Reading the attached files…")
            for i, item in enumerate(raw_files, 1):
                started_at = time.monotonic()
                block, meta = prepare_document_block(item, i, condense_fn=_condense, query=typed)
                parts.append(f"\n\n{block}")
                file_metas.append(meta)
                step = {"node": "read_file", "status": "ok", "duration_ms": _ms(time.monotonic() - started_at)}
                steps.append(step)
                log.info("step read_file ok", extra={"json_fields": {
                    **ids, "event": "step", **step, "file": meta["name"], "chars": meta["chars"]}})
                if on_step:
                    on_step("read_file", "ok")
                if should_stop and should_stop():
                    raise TurnCancelled()
        if parts:
            prompt = typed + "".join(parts)
        extra = {}
        if images:
            extra["images"] = images
        if file_metas:
            extra["files"] = file_metas
        if extra:
            extra["typed"] = typed
        message = HumanMessage(prompt, additional_kwargs=extra)
        stream_in: dict = {"messages": [message]}
        if check_math is not None:
            stream_in["check_math"] = bool(check_math)
        # "tasks" = node start/finish events, "messages" = (token chunk, metadata) from every LLM call
        for mode, data in graph.stream(stream_in, cfg,
                                       stream_mode=["tasks", "messages", "custom"]):
            if should_stop and should_stop():
                raise TurnCancelled()
            now = time.monotonic()
            if mode == "custom":                     # a node's status message (get_stream_writer)
                if on_notice and isinstance(data, dict) and data.get("notice"):
                    on_notice(data["notice"])
                continue
            if mode == "tasks":
                if "triggers" in data:               # task started
                    started[data["id"]] = now
                    if data["name"] in REPLY_NODES and on_notice:
                        # Gemini sends thought summaries only once it has finished thinking (often 30-60 s),
                        # so say so as the reply step starts rather than waiting for the first thought block
                        on_notice("Thinking… (the model reasons before writing; 30-60 s is normal)")
                    continue
                result = data.get("result") or {}
                result = dict(result) if isinstance(result, list) else result
                step_status = "error" if data.get("error") else "ok"
                if step_status == "ok" and any(isinstance(v, str) and v.startswith("(no results")
                                               for v in result.values()):
                    step_status = "degraded"         # researcher caught a tool/API error
                step = {"node": data["name"], "status": step_status,
                        "duration_ms": _ms(now - started.pop(data["id"], now))}
                steps.append(step)
                if on_route and data["name"] == "router" and result.get("route"):
                    on_route(result["route"])
                log.info("step %s %s", data["name"], step_status, extra={"json_fields": {
                    **ids, "event": "step", **step,
                    "error": str(data["error"])[:300] if data.get("error") else None}})
                if on_step and not (data["name"] == "math_check" and not result):   # skipped: nothing to show
                    on_step(data["name"], step_status)
                if found := sources_found(result):
                    by_node.append({"node": data["name"], "found": found})
                    if on_sources:
                        on_sources(data["name"], found)
                continue

            chunk, meta = data
            if not isinstance(chunk, AIMessageChunk):  # skip full messages re-emitted from state
                continue
            u = chunk.usage_metadata or {}
            reasoning = (u.get("output_token_details") or {}).get("reasoning", 0)
            usage["input_tokens"] += u.get("input_tokens", 0)
            usage["cached_tokens"] += (u.get("input_token_details") or {}).get("cache_read", 0)   # explicit cache hits
            usage["output_tokens"] += u.get("output_tokens", 0)
            usage["reasoning_tokens"] += reasoning
            if meta.get("langgraph_node") not in REPLY_NODES:
                continue
            if chunk.id and chunk.id != reply_run:   # a new model call: the reply (or a retry of it) starts over,
                if reply_run is not None:            # so drop what a failed earlier attempt had streamed
                    text, reply_tokens = "", 0
                reply_run = chunk.id
            reply_tokens += u.get("output_tokens", 0) - reasoning   # visible tokens only
            piece = _chunk_text(chunk)
            if piece:
                t_first = t_first or now
                t_last = now
                text += piece
                if on_token:
                    on_token(text)
        if hasattr(graph, "update_state"):
            _save_trace(graph, cfg, steps, by_node, file_metas, ids)
    except Exception as e:
        if isinstance(e, TurnCancelled) or (should_stop and should_stop()):
            status = "cancelled"
        else:
            status, error_code, error = "error", _error_code(e), str(e)[:500]
        raise
    finally:
        latency = time.monotonic() - t0
        values = graph.get_state(cfg).values
        turn = sum(isinstance(m, HumanMessage) for m in values.get("messages", []))
        tpot = (t_last - t_first) / (reply_tokens - 1) if t_first and reply_tokens > 1 else None
        # tools run this turn; an answer-only turn runs none (the state still holds the earlier turns' lists)
        calls = {"research": (values.get("tool_calls") or []) + (["url_reader"] if values.get("read_url") else []),
                 "activity": values.get("activity_calls") or []}.get(values.get("route"), [])
        fields = {**ids, "event": "request", "status": status, "error_code": error_code, "error": error,
                  "route": values.get("route"), "turn": turn,
                  "main_model": MAIN_MODEL.split(":", 1)[-1], "researcher_model": RESEARCHER_MODEL.split(":", 1)[-1],
                  "tool_calls": len(calls), "tool_call_counts": dict(Counter(calls)),
                  "latency_ms": _ms(latency),
                  "ttft_ms": _ms(t_first - t0 if t_first else None),
                  "tpot_ms": None if tpot is None else round(tpot * 1000, 2),
                  "reply_tokens": reply_tokens, **usage,
                  "steps": len(steps), "step_errors": sum(s["status"] != "ok" for s in steps),
                  "prompt_chars": len(prompt), "reply_chars": len(text),
                  "images": len(images), "files": len(file_metas)}
        if LOG_PROMPTS:
            fields["prompt"] = prompt[:500]
        log.log(logging.ERROR if status == "error" else logging.INFO,
                "request %s %s %sms", status, fields["route"], fields["latency_ms"],
                extra={"json_fields": fields})
    reply = text_of(values["messages"][-1])
    if MEMORY_AUTO and values.get("route") != "export":    # long-term memory, off the critical path ("give me
                                                           # a PDF" has nothing to learn from)
        # Send only the user's own typed text + attachment names (never untrusted 20k-char document bodies)
        mem_q = typed
        if file_metas:
            mem_q += f"\n[Attached files: {', '.join(m['name'] for m in file_metas)}]"
        if images:
            mem_q += f"\n[Attached images: {len(images)}]"
        threading.Thread(target=memory.after_turn, args=(mem_q, reply, thread_id), daemon=True).start()
    return reply
