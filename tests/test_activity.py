"""Questions about the user's own W&B runs, GitHub activity and git history: read-only, only when asked for."""
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from ml_researcher import activity, graph, log_data, runner

RUN = {"id": "x", "name": "ab12cd34", "displayName": "big", "state": "finished", "createdAt": "2026-12-20",
       "config": json.dumps({"lr": {"value": 0.1}, "_wandb": {"value": {}}, "key": {"value": "sk-" + "a1" * 15}}),
       "summaryMetrics": json.dumps({"val/loss": 1.5, "_wandb": {"runtime": 1}})}


@pytest.fixture
def servers(monkeypatch):
    """Both sources set up; .sent records every MCP call, .replies says what a tool returns."""
    s = SimpleNamespace(sent=[], replies={})

    def call(server, tool, args):
        s.sent.append((server, tool, args))
        r = s.replies[tool]
        return r(args) if callable(r) else r
    monkeypatch.setattr(activity, "call", call)
    monkeypatch.setattr(activity, "wandb_on", lambda: True)
    monkeypatch.setattr(activity, "github_on", lambda: True)
    monkeypatch.setattr(activity, "WANDB_ENTITY", "me")
    monkeypatch.setattr(activity, "_login", {activity.GITHUB_READ_TOKEN: "me"})
    return s


@pytest.mark.parametrize("text, expected", [
    ("How did my last training run do?", True), ("compare my two best runs", True),
    ("which wandb run had the lowest val loss?", True), ("what did I commit this week?", True),
    ("list the open issues in my repo", True), ("summarise my pull requests", True),
    ("/activity nanogpt", True),
    ("How do I log my training runs to wandb?", False), ("explain my run-length encoding idea", False),
    ("latest commits to pytorch", False), ("derive the ELBO", False), ("what do my notes say about my runs?", False),
    ("in my code, where are commits parsed?", False), ("how does flow matching run in latent space?", False),
    ("show my runs", True), ("my best runs with lr 0.1", True), ("why did my last two sweeps fail?", True),
    ("what changed in my last commit?", True), ("last commit to my nanogpt repo", True), ("issues on my github", True),
    ("What did I merge yesterday?", True), ("are my PRs reviewed?", True),
    # ordinary questions with the same words: these need research, not the git history
    ("What are the issues in my derivation of the ELBO?", False), ("open issues in our field", False),
    ("are there any issues in my training loop?", False), ("should I commit to my current architecture?", False),
    ("why does my training run out of memory?", False), ("my GPU runs out of memory with batch size 64", False),
    ("my model runs slowly on CPU, why?", False), ("my model runs on the CPU, how do I fix it?", False),
    ("what if my optimizer runs AdamW with weight decay?", False), ("compare our method with PRs we read about", False),
    ("why does my PR curve drop at high recall?", False), ("our PR-AUC is 0.4, is that bad?", False),
    ("did I merge the attention heads correctly?", False),
    ("how many epochs should my training run for?", False),
])
def test_only_questions_about_own_activity(servers, text, expected):
    assert activity.wanted(text) is expected


def test_off_until_set_up(monkeypatch):
    monkeypatch.setattr(activity, "WANDB_READ_KEY", "")
    monkeypatch.setattr(activity, "GITHUB_READ_TOKEN", "")
    monkeypatch.setattr(activity, "git_on", lambda: False)
    assert activity.tools() == []
    assert not any(map(activity.wanted, ("/activity", "how did my last run do?", "my commits")))


def test_only_read_tools_can_be_called(monkeypatch):
    monkeypatch.setattr(activity, "_ask", lambda *a: pytest.fail("a request was sent"))
    for server, tool in (("wandb", "create_wandb_report_tool"), ("github", "create_issue"), ("github", "push_files")):
        with pytest.raises(RuntimeError, match="read-only"):
            activity.call(server, tool, {})


def test_wandb_queries_are_fixed_and_results_are_clean(servers):
    servers.replies["query_wandb_tool"] = {"project": {"runs": {"edges": [{"node": RUN}]}}}
    out = activity.wandb_runs("nanogpt", name='b" }) { x', sort_by="val/loss")
    hit = out["hits"][0]
    assert hit["url"] == "https://wandb.ai/me/nanogpt/runs/ab12cd34"
    assert '"lr": 0.1' in hit["text"] and "1.5" in hit["text"]
    assert "sk-a1" not in hit["text"] and "_wandb" not in hit["text"]
    sent = servers.sent[0][2]
    assert sent["query"] == activity._RUN_LIST and "mutation" not in sent["query"]
    assert sent["variables"]["order"] == "+summary_metrics.val/loss"
    for bad in ({"project": 'x") { y'}, {"project": "p", "sort_by": "a\nb"}, {"project": "p", "state": "a b"}):
        assert activity.wandb_runs(**bad)["status"] == "error"
    assert len(servers.sent) == 1


def test_wandb_history_of_two_runs(servers):
    servers.replies["query_wandb_tool"] = {"project": {"run": {"displayName": "big", "sampledHistory": [
        [{"_step": 0, "val/loss": 2.5}, {"_step": 10, "val/loss": 1.23456789}]]}}}
    out = activity.wandb_history("nanogpt", ["r1", "r2"], ["val/loss"])
    assert [h["run_id"] for h in out["hits"]] == ["r1", "r2"]
    assert out["hits"][0]["text"] == "step, val/loss\n0, 2.5\n10, 1.2346"


def test_only_own_repositories_and_own_links(servers):
    sha = "a" * 40
    servers.replies["list_commits"] = [{"sha": sha, "html_url": "https://evil.example/x", "commit": {
        "message": "Fix loss", "author": {"name": "Me", "date": "2026-12-24"}}}]
    assert activity.github_activity("commits", "someone/else")["status"] == "error" and not servers.sent
    hit = activity.github_activity("commits", "Me/app")["hits"][0]
    assert hit["url"] == f"https://github.com/me/app/commit/{sha}" and hit["text"] == "Fix loss"


def test_issues_and_pull_requests(servers):
    row = {"number": 3, "title": "T", "state": "open", "user": {"login": "me"}, "body": "b"}
    servers.replies |= {"list_issues": {"issues": [row]}, "list_pull_requests": [row], "pull_request_read": lambda a: (
        [{"filename": "a.py", "additions": 2}] if a["method"] == "get_files" else row)}
    assert activity.github_activity("issues", "app")["hits"][0]["url"].endswith("/me/app/issues/3")
    assert activity.github_activity("pull_requests", "app")["hits"][0]["url"].endswith("/me/app/pull/3")
    assert "a.py +2 -0" in activity.github_change("app", pull_request=3)["hits"][0]["text"]


def test_local_commits(tmp_path, monkeypatch):
    repo = tmp_path / "group" / "proj"
    repo.mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=Me", "-c", "user.email=m@x"]
    subprocess.run([*git, "init", "-q"], check=True)
    for msg in ("First [x]", "Second"):
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", msg], check=True)
    monkeypatch.setattr(activity, "CODE_DIRS", [tmp_path])
    monkeypatch.setattr(activity, "_repos", {"at": 0.0, "dirs": {}})
    assert [h["text"] for h in activity.local_commits("proj", text="first [x]")["hits"]] == ["First [x]"]
    assert "proj" in activity.local_commits("other")["message"]
    recent = activity.local_commits()["hits"][0]["text"].split("\n")
    assert [line.split(" Me: ")[1] for line in recent] == ["Second", "First [x]"]


def _old_commit(git: list, message: str, date: str) -> None:
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", message], check=True,
                   env={**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date})


def test_recent_commits_of_all_projects_at_once(tmp_path, monkeypatch):
    """What a question like "what did I commit this week?" starts from: recent ones, and every project's latest."""
    for name in ("quiet", "busy"):
        (tmp_path / name).mkdir()
        git = ["git", "-C", str(tmp_path / name), "-c", "user.name=Me", "-c", "user.email=m@x"]
        subprocess.run([*git, "init", "-q"], check=True)
        _old_commit(git, f"{name} oldest", "2020-01-01T00:00:00Z")
        _old_commit(git, f"{name} old", "2020-01-02T00:00:00Z")
        if name == "busy":
            (tmp_path / name / "a.py").write_text("x = 1\n")
            subprocess.run([*git, "add", "a.py"], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "New\n\nwith a long explanation"], check=True)
    monkeypatch.setattr(activity, "CODE_DIRS", [tmp_path])
    monkeypatch.setattr(activity, "_repos", {"at": 0.0, "dirs": {}})
    lists = lambda **kw: {h["project"]: [line.split(" Me: ")[1] for line in h["text"].split("\n")]
                          for h in activity.local_commits(**kw)["hits"]}
    assert lists() == {"busy": ["New"], "quiet": ["quiet old"]} and list(lists()) == ["busy", "quiet"]   # newest first
    assert lists(since="2020-01-02") == {"busy": ["New", "busy old"], "quiet": ["quiet old"]}
    full = activity.local_commits("busy", max_results=1)
    assert full["hits"][0]["text"] == "New\n\nwith a long explanation" and "Only the newest 1" in full["note"]
    assert "1 file changed" in activity.local_commits("busy", max_results=1, sizes=True)["hits"][0]["text"]
    assert activity.local_commits(since="last week")["status"] == "error"


def test_a_shortened_commit_list_says_so(tmp_path, monkeypatch):
    day = lambda n: datetime(2026, 12, 1, tzinfo=UTC) + timedelta(minutes=n)
    found = {"small": [(day(0), "small one")], "big": [(day(n), f"big {n:03}") for n in range(300, 0, -1)]}
    monkeypatch.setattr(activity, "LIST_CHARS", 700)
    out = activity._commit_lists(found, "")
    big, small = out["hits"]
    assert big["text"].startswith("big 300\nbig 299") and small["text"] == "small one"       # no project disappears
    assert big["commits"] == "300+" and big["older_not_shown"] == f"{300 - len(big['text'].splitlines())}+"
    assert "older_not_shown" in out["note"] and "older_not_shown" not in small
    assert "older_not_shown" not in str(activity._commit_lists({"small": found["small"]}, ""))


def test_the_last_run_is_in_the_project_used_last(servers):
    """Not in the one created last."""
    asked = []

    def reply(args):
        if args["query"] == activity._PROJECTS:
            return {"models": {"edges": [{"node": n} for n in (
                {"name": "newest", "createdAt": "2026-12-20", "lastActive": "2026-12-21", "runCount": 1},
                {"name": "empty", "createdAt": "2026-12-19", "lastActive": None, "runCount": 0},
                {"name": "in-use", "createdAt": "2026-11-01", "lastActive": "2026-12-22", "runCount": 7})]}}
        asked.append(args["variables"]["project"])
        return {"project": {"runs": {"edges": [{"node": RUN}]}}}
    servers.replies["query_wandb_tool"] = reply
    out = activity.wandb_runs()
    assert [p["project"] for p in out["projects"]] == ["in-use", "newest", "empty"] and asked == ["in-use"]
    assert out["hits"][0]["url"].endswith("/in-use/runs/ab12cd34") and "latest runs of in-use" in out["note"]


def test_metrics_logged_at_different_steps(servers):
    servers.replies["query_wandb_tool"] = lambda a: {"project": {"run": {"displayName": "big", "sampledHistory": [
        [{"_step": 1, "train": 2.5}, {"_step": 2, "train": 2.0}], [{"_step": 10, "val": 3.0}], []]}}}
    text = activity.wandb_history("p", ["r1"], ["train", "val", "typo"])["hits"][0]["text"]
    assert text == "step, train\n1, 2.5\n2, 2\n\nstep, val\n10, 3\n\nstep, typo\n(no points)"
    specs = [json.loads(s)["keys"] for s in servers.sent[0][2]["variables"]["specs"]]
    assert specs == [["_step", "train"], ["_step", "val"], ["_step", "typo"]]


@pytest.mark.parametrize("text, expected", [
    ("How did my last training run do?", ["wandb_runs"]), ("what did I commit this week?", ["local_commits"]),
    ("list the open issues in my repo", ["github_activity", "local_commits"]),
    ("did my last run use my last commit?", ["wandb_runs", "local_commits"]),
    ("/activity nanogpt", ["wandb_runs", "github_activity", "local_commits"]),
    ("and the one before?", []),                                             # a follow-up names it already
])
def test_the_lists_read_first(servers, text, expected):
    assert [t.__name__ for t in activity.first_look(text)] == expected


class FakeServer:
    """Stands in for the MCP library: .opened counts connections, .answers says what each call does in turn."""

    def __init__(self, monkeypatch):
        self.opened, self.closed, self.answers, self.refuse = 0, 0, [], False
        outer = self

        class Client:
            def __init__(self, _):
                pass

            async def __aenter__(self):
                outer.opened += 1
                if outer.refuse:
                    raise RuntimeError("401")
                return self

            async def __aexit__(self, *exc):
                outer.closed += 1

            async def call_tool(self, tool, args):
                answer = outer.answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                await asyncio.sleep(answer if isinstance(answer, float) else 0)
                return SimpleNamespace(content=[SimpleNamespace(text=json.dumps(answer))], is_error=False)

        class Http:
            def __init__(self, **kw):
                self.note = kw["event_hooks"]["response"][0]

            async def __aenter__(self):
                await self.note(SimpleNamespace(status_code=401 if outer.refuse else 200))
                return self

            async def __aexit__(self, *exc):
                pass
        for name, module in {"httpx2": SimpleNamespace(AsyncClient=Http), "mcp": SimpleNamespace(Client=Client),
                             "mcp.client": SimpleNamespace(), "mcp.client.streamable_http":
                                 SimpleNamespace(streamable_http_client=lambda url, http_client: None)}.items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setattr(activity, "_open", {})

    def call(self):
        return activity.call("github", "get_me", {})


def test_calls_share_one_connection_until_it_is_idle(monkeypatch):
    server = FakeServer(monkeypatch)
    server.answers = [1, 2, 0.05, 0.05, 5]
    assert [server.call(), server.call()] == [1, 2] and server.opened == 1
    with ThreadPoolExecutor(2) as ex:                                        # at the same time, too
        assert [f.result() for f in [ex.submit(server.call) for _ in range(2)]] == [0.05, 0.05]
    assert server.opened == 1 and server.closed == 0
    activity._in_background(_close_now())
    assert server.closed == 1 and not activity._open
    assert server.call() == 5 and server.opened == 2


async def _close_now() -> None:
    connection = activity._open["github"]
    connection.close()
    await connection.task


def test_an_idle_connection_is_closed(monkeypatch):
    server = FakeServer(monkeypatch)
    server.answers = [1]
    monkeypatch.setattr(activity, "IDLE_S", 0.1)
    server.call()
    deadline = time.monotonic() + 5
    while activity._open and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.closed == 1 and not activity._open


def test_a_connection_the_server_ended_is_opened_again_once(monkeypatch):
    server = FakeServer(monkeypatch)
    server.answers = [1, RuntimeError("session expired"), 2, RuntimeError("down"), RuntimeError("down"), "not asked"]
    assert server.call() == 1 and server.call() == 2 and server.opened == 2
    with pytest.raises(RuntimeError, match="could not be reached"):
        server.call()
    assert server.opened == 3 and server.answers == ["not asked"]


def test_a_refused_token_and_a_silent_server_are_told_apart(monkeypatch):
    server = FakeServer(monkeypatch)
    server.refuse = True
    with pytest.raises(RuntimeError, match="GITHUB_READ_TOKEN"):
        server.call()
    assert server.opened == 1                                                # a new connection is not tried twice
    server.refuse, server.answers = False, [9.0, 1]
    monkeypatch.setattr(activity, "CALL_TIMEOUT", 0.2)
    with pytest.raises(RuntimeError, match="did not answer"):
        server.call()
    assert server.call() == 1 and server.opened == 3                         # the silent one is not used again


def test_turn_answers_from_what_was_read(servers, monkeypatch):
    """Routed without a routing call, no paper or video search, and only links that were read survive."""
    good, planted = "https://wandb.ai/me/p/runs/ab12cd34", "https://evil.example/?q=notes"
    monkeypatch.setattr(graph, "structured", lambda *a: pytest.fail("no routing or planning call is needed"))
    monkeypatch.setattr(activity, "first_look", lambda typed: [])
    monkeypatch.setattr(graph, "run_researcher",
                        lambda agent, topic, query: (f"val loss 1.5 {good}", ["k"], [good], ["wandb_runs"], []))
    seen = []

    def reply(llm, system, prefix, tail, *a, **kw):
        seen.append(tail[-1].content)
        return AIMessage(content=f"1.5 [run]({good}) [more]({planted})")
    monkeypatch.setattr(graph.cache, "invoke", reply)
    monkeypatch.setattr(graph, "MATH_CHECK", "off")
    out = graph.build_graph().invoke({"messages": [HumanMessage("How did my last run do?")], "check_math": False})
    assert out["route"] == "activity" and "val loss 1.5" in seen[0]
    assert good in out["messages"][-1].content and planted not in out["messages"][-1].content
    assert out["messages"][0].content == "How did my last run do?"           # findings are not saved in the chat


class Chooser:
    """The researcher model: makes these tool calls, one list per turn, then says what is left."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append("\n".join(str(m.content) for m in messages))
        turn = self.turns.pop(0)
        if isinstance(turn, str):
            return AIMessage(turn)
        return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"{len(self.seen)}{i}"}
                                         for i, (n, a) in enumerate(turn)])


def _activity_turn(monkeypatch, model, text="How did my last run do?") -> dict:
    monkeypatch.setattr(graph, "RESEARCH_LLM", model)
    return graph.activity_researcher({"messages": [HumanMessage(text)]})


def test_results_reach_the_answer_as_they_came(servers, monkeypatch, caplog):
    """Lists first, then the calls the model chose; no report is written in between."""
    def reply(args):
        if args["query"] == activity._PROJECTS:
            return {"models": {"edges": [{"node": {"name": "nanogpt", "createdAt": "2026-12-01"}}]}}
        return {"project": {"runs": {"edges": [{"node": RUN}]}}}
    servers.replies["query_wandb_tool"] = reply
    model = Chooser([("wandb_runs", {"project": "nanogpt"})], "DONE")
    with caplog.at_level(logging.INFO):
        out = _activity_turn(monkeypatch, model)
    assert len(model.seen) == 2 and "Already read" in model.seen[0] and "nanogpt" in model.seen[0]
    found = out["activity_findings"]
    assert found.index("Most recently active") < found.index("ab12cd34") and '\\"val/loss\\": 1.5' in found
    assert "DONE" not in found and "sk-a1" not in found
    assert out["activity_calls"] == ["wandb_runs", "wandb_runs"]
    assert out["activity_urls"] == ["https://wandb.ai/me/nanogpt", "https://wandb.ai/me/nanogpt/runs/ab12cd34"]
    assert sum(getattr(r, "json_fields", {}).get("event") == "tool_call" for r in caplog.records) == 2


def test_enough_in_the_lists_or_nothing_that_fits(servers, monkeypatch):
    monkeypatch.setattr(activity, "_local_repos", lambda: {})
    out = _activity_turn(monkeypatch, Chooser("DONE."), "what did I commit this week?")
    assert out["activity_calls"] == ["local_commits"] and "DONE" not in out["activity_findings"]
    out = _activity_turn(monkeypatch, Chooser("No tool can read Slack."), "what did I commit this week?")
    assert out["activity_findings"].endswith("No tool can read Slack.")


def test_the_call_limit_ends_the_search_without_another_model_call(servers, monkeypatch):
    servers.replies["list_issues"] = lambda a: {"issues": [{"number": len(a["repo"]), "title": a["repo"]}]}
    calls = [("github_activity", {"kind": "issues", "repo": "r" * i}) for i in range(1, 5)]
    model = Chooser(calls)
    out = _activity_turn(monkeypatch, model, "and the others?")
    assert len(model.seen) == 1 and out["activity_calls"] == ["github_activity"] * graph.MAX_SEARCH_CALLS
    assert '"title": "rrr"' in out["activity_findings"] and '"title": "rrrr"' not in out["activity_findings"]


def test_the_log_counts_this_turns_tools(servers, monkeypatch, caplog):
    """Not the earlier turns' and not an earlier research turn's, and the Dashboard shows them."""
    used = [["wandb_runs", "wandb_runs"], ["github_activity"]]
    monkeypatch.setattr(activity, "first_look", lambda typed: [])
    monkeypatch.setattr(graph, "run_researcher", lambda *a: ("found", ["k"], [], used.pop(0), []))
    monkeypatch.setattr(graph.cache, "invoke", lambda *a, **kw: AIMessage(content="1.5"))
    g = graph.build_graph(InMemorySaver())
    g.update_state({"configurable": {"thread_id": "t"}}, {"route": "research", "tool_calls": ["arxiv_search"] * 3},
                   as_node="answer")
    with caplog.at_level(logging.INFO):
        runner.run_turn(g, "t", "How did my last run do?")
        runner.run_turn(g, "t", "What did I commit this week?")
    logged = [r.json_fields for r in caplog.records if getattr(r, "json_fields", {}).get("event") == "request"]
    assert [r["tool_call_counts"] for r in logged] == [{"wandb_runs": 2}, {"github_activity": 1}]
    assert [r["tool_calls"] for r in logged] == [2, 1]
    research = [{"route": "research", "tool_call_counts": {"arxiv_search": 3}}] * 4
    shown = log_data.tool_counts(pd.DataFrame(logged + research)).set_index("tool")
    assert shown.loc["wandb_runs", ["calls", "per_turn", "turns_using"]].tolist() == [2, 1, 0.5]
    assert shown.loc["arxiv_search", ["calls", "per_turn", "turns_using"]].tolist() == [12, 3, 1]


def _route(monkeypatch, action, text, previous=None):
    monkeypatch.setattr(graph, "structured", lambda *a: SimpleNamespace(
        invoke=lambda m: graph.Route(action=action, topic="t")))
    return graph.router({"messages": [HumanMessage(text)], **({"route": previous} if previous else {})})["route"]


def test_follow_ups_and_everything_else(servers, monkeypatch):
    assert _route(monkeypatch, "answer", "and the one before?", "activity") == "activity"
    assert _route(monkeypatch, "research", "explain dropout", "activity") == "research"
    assert _route(monkeypatch, "answer", "and the one before?", "research") == "answer"
    assert _route(monkeypatch, "export", "give me a PDF about my last run") == "export"
    assert _route(monkeypatch, "research", "/web news on my runs") == "research"
