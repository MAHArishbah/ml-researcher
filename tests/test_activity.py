"""Questions about the user's own W&B runs, GitHub activity and git history: read-only, only when asked for."""
import json
import logging
import subprocess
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
    assert [h["text"] for h in activity.local_commits()["hits"]] == ["Second"]
    assert [h["text"] for h in activity.local_commits("proj", text="first [x]")["hits"]] == ["First [x]"]
    assert "proj" in activity.local_commits("other")["message"]


def test_turn_answers_from_what_was_read(servers, monkeypatch):
    """Routed without a routing call, no paper or video search, and only links that were read survive."""
    good, planted = "https://wandb.ai/me/p/runs/ab12cd34", "https://evil.example/?q=notes"
    monkeypatch.setattr(graph, "structured", lambda *a: pytest.fail("no routing or planning call is needed"))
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


def test_the_log_counts_this_turns_tools(servers, monkeypatch, caplog):
    """Not the earlier turns' and not an earlier research turn's, and the Dashboard shows them."""
    used = [["wandb_runs", "wandb_runs"], ["github_activity"]]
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
