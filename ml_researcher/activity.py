"""The user's own W&B runs, GitHub activity and local git history, read-only, for questions about them (graph.router).

W&B and GitHub are reached through their official hosted MCP servers. Those servers also offer tools that write, so:
  - only the tools in READ_TOOLS can be called at all, and GitHub's server is asked for its read-only mode;
  - W&B's query tool takes any GraphQL, mutations included: the queries are fixed here, the model fills in only
    checked names and numbers;
  - only repositories of the GitHub user who owns the token are read.
What comes back is untrusted text (issue titles, run names ...): secrets are redacted and the links are built here.

Off until set up: WANDB_READ_KEY / GITHUB_READ_TOKEN in .env, plus `pip install -r requirements-mcp.txt`. Local git
needs neither.
"""
import asyncio
import contextlib
import json
import logging
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from importlib.util import find_spec
from itertools import zip_longest
from pathlib import Path

from . import codeindex
from .config import CODE_DIRS, GITHUB_READ_TOKEN, WANDB_ENTITY, WANDB_READ_KEY

log = logging.getLogger("ml_researcher.activity")
URLS = {"wandb": "https://mcp.withwandb.com/mcp", "github": "https://api.githubcopilot.com/mcp/readonly"}
READ_TOOLS = {"wandb": {"query_wandb_tool"},
              "github": {"get_me", "search_repositories", "list_commits", "get_commit", "list_issues",
                         "list_pull_requests", "pull_request_read"}}
CALL_TIMEOUT = 30.0                       # s for one call, connecting included
IDLE_S = 300.0                            # a connection is kept open this long after its last call
MAX_ITEMS = 20
MAX_KEYS = 40                             # config values / metrics kept per run
HISTORY_POINTS = 40
LATEST_RUNS = 3                           # shown with the list of projects
TEXT_CHARS = 2000                         # of one issue, pull request or commit message
RECENT_DAYS = 14                          # commits listed when no project is named,
MAX_LOOK, LIST_CHARS = 200, 9000          # ... at most this many per project, and characters in all

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}")
_METRIC = re.compile(r"[\w][\w ./:@\-]{0,99}")
_SHA = re.compile(r"[0-9a-fA-F]{7,40}")
_DAY = re.compile(r"\d{4}-\d\d-\d\d")


# ---------- which questions this is for ----------
# "my last two runs", but not across a preposition: "our method with PRs"
_OWN = r"\b(?:my|our)\s+(?:(?!(?:with|in|on|to|for|from|of|and|or|than|against)\b)[\w&/.\-]+\s+){0,3}?"
_WANDB_WORD = r"(?:\bwandb\b|\bw&b|\bweights\s*(?:&|and)\s*biases\b)"
_RUNS = re.compile(rf"{_OWN}(?<!to )(?:runs?|sweeps?)\b|\bmy\s+{_WANDB_WORD}"
                   rf"|^(?=.*{_WANDB_WORD}).*\b(?:last|latest|newest|recent|best|which|compare|list|show)\s+"
                   r"(?:[\w&/.\-]+\s+){0,3}?(?<!to )runs?\b", re.IGNORECASE | re.DOTALL)
# "run" as a verb: my GPU runs out of memory, my model runs on the CPU
_RUN_VERB = re.compile(r"\bruns?\s+(?:out|into|slow(?:ly|er)?|fast(?:er)?)\b"
                       r"|\b(?:models?|[cgt]pus?|code|scripts?|loops?|optimi[sz]ers?|networks?|notebooks?|laptop|computer"
                       r"|machine|program|app|server|pipeline|kernel)\s+runs?\s+(?:on|in|at|with|without|for|only|the|an?"
                       r"|and|adamw?|sgd)\b|\bshould\s+(?:my|our)\s+(?:[\w\-]+\s+){0,3}?run\b", re.IGNORECASE)
_REPO = r"(?:my|our)\s+(?:[\w.\-]+\s+){0,3}?(?:repos?|repositor(?:y|ies)|github)\b"
# PR is also precision-recall: "my PR curve"
_PRS = r"(?:pull\s+requests?|prs?(?![\s\-]+(?:curves?|auc|area|plots?|space|scores?)\b))"
# "issues in my derivation" and "commit to my architecture" are ordinary questions: those words need a repository
_CHANGES = re.compile(rf"{_OWN}(?:commits?|{_PRS}|github\s+issues?|git\s+(?:log|history))\b"
                      rf"|\b(?:commits|{_PRS})\s+(?:in|on|to|of|from)\s+(?:my|our)\b"
                      rf"|\b(?:commit|issues?)\s+(?:in|on|to|of|from|for)\s+{_REPO}"
                      r"|\bmy\s+github\b|\bdid\s+i\s+commit\b|\b(?:what|when|which)\b.*\bdid\s+i\s+(?:push|merge)\b",
                      re.IGNORECASE)
_ON_GITHUB = re.compile(rf"\b(?:github|issues?|merged?|{_PRS})\b", re.IGNORECASE)   # not in the local history
_HOW_TO = re.compile(r"^\s*(?:how\s+(?:do|can|could|should|would|to)\b|can\s+you\s+explain|explain\b)", re.IGNORECASE)
_OWN_FILES = re.compile(r"\bmy\s+(?:own\s+)?(?:notes?|code|notebooks?)\b", re.IGNORECASE)
_COMMAND = re.compile(r"(?<!\S)/activity(?!\S)", re.IGNORECASE)


def _mcp(token: str) -> bool:
    return bool(token) and find_spec("mcp") is not None


def wandb_on() -> bool:
    return _mcp(WANDB_READ_KEY)


def github_on() -> bool:
    return _mcp(GITHUB_READ_TOKEN)


def git_on() -> bool:
    return shutil.which("git") is not None


def wanted(typed: str) -> bool:
    """The message asks about the user's own runs, commits, issues or pull requests and that source is set up, or
    says /activity. How-to questions and ones about notes or code stay with research."""
    if _COMMAND.search(typed):
        return bool(tools())
    if _HOW_TO.search(typed) or _OWN_FILES.search(typed):
        return False
    runs = wandb_on() and _RUNS.search(_RUN_VERB.sub(" ", typed))
    return bool(runs or ((github_on() or git_on()) and _CHANGES.search(typed)))


def first_look(typed: str) -> list:
    """The lists (tools called without arguments) that answering this message nearly always starts from: projects, own
    repositories, recent commits. Read together before the model chooses, they save it a round. Empty for a follow-up:
    the conversation already names the project."""
    if not wanted(typed):
        return []
    runs, changes = _RUNS.search(_RUN_VERB.sub(" ", typed)), _CHANGES.search(typed)
    unclear = not (runs or changes)                             # only "/activity" says what it is about
    return [*([wandb_runs] if wandb_on() and (runs or unclear) else []),
            *([github_activity] if github_on() and (unclear or (changes and _ON_GITHUB.search(typed))) else []),
            *([local_commits] if git_on() and (changes or unclear) else [])]


# ---------- MCP ----------
class _Connection:
    """An open connection to one MCP server, shared by its calls: opening one takes 2 to 4 s, a call 0.5 to 1 s. The
    library wants it closed by the task that opened it, so that task waits here until it has been idle for IDLE_S."""

    def __init__(self, server: str):
        self.server, self.used = server, time.monotonic()
        self.statuses = deque(maxlen=20)                        # HTTP codes: the library doesn't say "wrong token"
        self.ready = asyncio.get_running_loop().create_future()
        self.ready.add_done_callback(lambda f: f.cancelled() or f.exception())   # nobody may be waiting any more
        self.closing = asyncio.Event()
        self.task = asyncio.create_task(self._hold())

    async def _hold(self) -> None:
        try:
            import httpx2
            from mcp import Client
            from mcp.client.streamable_http import streamable_http_client
            token = WANDB_READ_KEY if self.server == "wandb" else GITHUB_READ_TOKEN
            headers = {"Authorization": f"Bearer {token}"}
            if self.server == "github":
                # lockdown: leaves out text by people without write access to a public repository ("best effort")
                headers |= {"X-MCP-Readonly": "true", "X-MCP-Lockdown": "true",
                            "X-MCP-Toolsets": "context,repos,issues,pull_requests"}

            async def note(response) -> None:
                self.statuses.append(response.status_code)
            async with (httpx2.AsyncClient(headers=headers, timeout=CALL_TIMEOUT,
                                           event_hooks={"response": [note]}) as http,
                        Client(streamable_http_client(URLS[self.server], http_client=http)) as client):
                self.ready.set_result(client)
                while not self.closing.is_set() and (left := self.used + IDLE_S - time.monotonic()) > 0:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self.closing.wait(), left)
        except Exception as e:
            if not self.ready.done():
                self.ready.set_exception(e)
            log.debug("%s MCP connection ended: %s", self.server, type(e).__name__)
        finally:
            self.close()

    def close(self) -> None:
        self.closing.set()
        if _open.get(self.server) is self:
            del _open[self.server]


_open: dict[str, _Connection] = {}                              # only used in the loop below
_loop, _loop_lock = None, threading.Lock()


def _in_background(coroutine):
    """Run it in the one event loop that owns the connections (a daemon thread) and return its result."""
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="activity-mcp", daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coroutine, _loop).result()


async def _ask(server: str, tool: str, args: dict, statuses: list):
    """One tool call on the open connection, or on a new one. statuses receives the HTTP codes of a failed call."""
    async with asyncio.timeout(CALL_TIMEOUT):
        for last in (False, True):
            kept = _open.get(server)
            connection = _open[server] = kept or _Connection(server)
            answered = False
            try:
                client = await asyncio.shield(connection.ready)
                connection.used = time.monotonic()
                result = await client.call_tool(tool, args)
                connection.used, answered = time.monotonic(), True
                return result
            except Exception:                                   # the server may have ended a kept connection: once more
                if last or not kept:
                    raise
            finally:
                if not answered:
                    connection.close()
                    statuses.extend(connection.statuses)


def call(server: str, tool: str, args: dict):
    """The JSON (or text) one read-only MCP tool returned. Raises RuntimeError with a message fit for the user."""
    if tool not in READ_TOOLS[server]:
        raise RuntimeError(f"{tool} is not on the list of read-only tools")
    name, setting = ("W&B", "WANDB_READ_KEY") if server == "wandb" else ("GitHub", "GITHUB_READ_TOKEN")
    statuses = []
    try:
        result = _in_background(_ask(server, tool, args, statuses))
    except TimeoutError:
        raise RuntimeError(f"{name} did not answer within {CALL_TIMEOUT:.0f} s") from None
    except Exception as e:
        code = next((c for c in reversed(statuses) if c >= 400), None)
        log.warning("%s MCP call failed: %s %s", server, type(e).__name__, code or "", extra={"json_fields": {
            "event": "activity_error", "server": server, "tool": tool, "error_type": type(e).__name__, "code": code}})
        why = f"refused the token: check {setting} in .env" if code in (401, 403) else "could not be reached"
        raise RuntimeError(f"{name} {why}") from None
    text = "\n".join(t for block in result.content if (t := getattr(block, "text", None)))
    if result.is_error:
        raise RuntimeError(f"{name}: {_clean(text, 300)}")
    try:
        return json.loads(text)
    except ValueError:
        return text


def _clean(text, limit: int = TEXT_CHARS) -> str:
    text = codeindex.redact(str(text or ""))[0].strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " […]"


def _tool(fn):
    """Errors become a result the model can report, as in tools.py."""
    from functools import wraps

    @wraps(fn)
    def run(*args, **kwargs):
        try:
            return {"status": "ok", **fn(*args, **kwargs)}
        except Exception as e:
            return {"status": "error", "message": _clean(e, 300)}
    return run


def _count(n) -> int:
    return min(max(int(n), 1), MAX_ITEMS)


def _checked(pattern: re.Pattern, value: str, what: str) -> str:
    value = str(value or "").strip()
    if not pattern.fullmatch(value):
        raise ValueError(f"invalid {what}: {value[:80]!r}")
    return value


# ---------- W&B ----------
_VIEWER = "query Viewer { viewer { entity } }"
_PROJECTS = """query Projects($entity: String!, $limit: Int) {
  models(entityName: $entity, first: $limit) {
    edges { node { id name createdAt lastActive runCount } } pageInfo { endCursor hasNextPage } } }"""
_RUN_LIST = """query Runs($entity: String!, $project: String!, $limit: Int, $order: String, $filters: JSONString) {
  project(name: $project, entityName: $entity) {
    runs(first: $limit, order: $order, filters: $filters) {
      edges { node { id name displayName state createdAt heartbeatAt tags notes commit config summaryMetrics } }
      pageInfo { endCursor hasNextPage } } } }"""
_HISTORY = """query History($entity: String!, $project: String!, $run: String!, $specs: [JSONString!]!) {
  project(name: $project, entityName: $entity) { run(name: $run) { displayName sampledHistory(specs: $specs) } } }"""
_entity: dict = {}


def _gql(query: str, variables: dict) -> dict:
    data = call("wandb", "query_wandb_tool", {"query": query, "variables": variables,
                                              "max_items": variables.get("limit", MAX_ITEMS)})
    if not isinstance(data, dict):
        raise RuntimeError(f"W&B: {_clean(data, 300)}")
    if errors := data.get("errors"):
        raise RuntimeError(f"W&B: {_clean(json.dumps(errors), 300)}")
    return data.get("data") or data


def _wandb_entity() -> str:
    if WANDB_ENTITY:
        return _checked(_NAME, WANDB_ENTITY, "WANDB_ENTITY")
    if WANDB_READ_KEY not in _entity:
        _entity[WANDB_READ_KEY] = _checked(_NAME, (_gql(_VIEWER, {}).get("viewer") or {}).get("entity"), "W&B entity")
    return _entity[WANDB_READ_KEY]


def _flat(raw, drop: tuple = ()) -> dict:
    """A run's config or summary (a JSON string) as short {name: value}, without W&B's own bookkeeping."""
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {}
    out = {}
    for k, v in (data or {}).items():
        if k in drop or (k.startswith("_") and k not in ("_step", "_runtime")):
            continue
        v = v["value"] if isinstance(v, dict) and "value" in v else v
        out[k] = v if isinstance(v, (int, float, bool)) or v is None else str(v)[:100]
        if len(out) >= MAX_KEYS:
            break
    return out


@_tool
def wandb_runs(project: str = "", name: str = "", state: str = "", sort_by: str = "", lowest_first: bool = True,
               max_results: int = 10) -> dict:
    """List the user's own Weights & Biases runs with their settings and final metrics, newest first.

    Args:
        project: W&B project name. Leave empty to get all projects and the latest runs of the most recently active one.
        name: only runs whose display name contains this text.
        state: only runs in this state: running, finished, failed or crashed.
        sort_by: a final metric to rank by, e.g. val_loss, instead of newest first.
        lowest_first: with sort_by: True = lowest value first (losses), False = highest first (accuracies).
        max_results: runs to return (1-20).
    """
    entity, n = _wandb_entity(), _count(max_results)
    if not project:
        nodes = [e["node"] for e in _gql(_PROJECTS, {"entity": entity, "limit": MAX_ITEMS})["models"]["edges"]]
        nodes = sorted((p for p in nodes if _NAME.fullmatch(p["name"])), reverse=True,
                       key=lambda p: p.get("lastActive") or p.get("createdAt") or "")
        found = {"projects": [{"project": p["name"], "last_active": p.get("lastActive"), "runs": p.get("runCount"),
                               "url": f"https://wandb.ai/{entity}/{p['name']}"} for p in nodes],
                 "note": "Most recently active project first. Call again with a project to see its runs."}
        latest = wandb_runs(nodes[0]["name"], max_results=LATEST_RUNS).get("hits") if nodes else None
        if latest:
            found |= {"hits": latest, "note": f"Most recently active project first; hits: the latest runs of "
                                              f"{nodes[0]['name']}. Call again with another project to see its runs."}
        return found
    project = _checked(_NAME, project, "project")
    filters = {}
    if name:
        filters["display_name"] = {"$regex": re.escape(name[:100])}
    if state:
        filters["state"] = _checked(_NAME, state.lower(), "state")
    order = (("+" if lowest_first else "-") + "summary_metrics." + _checked(_METRIC, sort_by, "metric") if sort_by
             else "-created_at")
    found = _gql(_RUN_LIST, {"entity": entity, "project": project, "limit": n, "order": order,
                             "filters": json.dumps(filters)}).get("project")
    if not found:
        raise RuntimeError(f"W&B has no project {entity}/{project}")
    hits = []
    for r in (e["node"] for e in found["runs"]["edges"][:n]):
        details = {"settings": _flat(r.get("config"), ("_wandb",)), "final_metrics": _flat(r.get("summaryMetrics"))}
        if r.get("notes"):
            details["notes"] = r["notes"]
        hits.append({"run_id": r["name"], "run": _clean(r.get("displayName"), 200), "state": r.get("state"),
                     "started": r.get("createdAt"), "last_seen": r.get("heartbeatAt"), "commit": r.get("commit"),
                     "tags": r.get("tags") or [], "url": f"https://wandb.ai/{entity}/{project}/runs/{r['name']}",
                     "text": _clean(json.dumps(details, ensure_ascii=False), 6000)})
    return {"hits": hits}


@_tool
def wandb_history(project: str, run_ids: list[str], metrics: list[str]) -> dict:
    """Read how metrics changed during one or a few of the user's W&B runs (about 40 points each).

    Args:
        project: W&B project name.
        run_ids: 1 to 3 run ids from wandb_runs (run_id, not the display name).
        metrics: 1 to 5 metric names exactly as in final_metrics, e.g. ["train/loss", "val/loss"].
    """
    entity, project = _wandb_entity(), _checked(_NAME, project, "project")
    keys = [_checked(_METRIC, m, "metric") for m in metrics[:5]]
    if not keys or not run_ids:
        raise ValueError("give at least one run id and one metric")
    hits = []
    for run in (_checked(_NAME, r, "run id") for r in run_ids[:3]):
        # one series per metric: asked for together, W&B returns only the steps that have all of them, often none
        found = (_gql(_HISTORY, {"entity": entity, "project": project, "run": run, "specs": [
            json.dumps({"keys": ["_step", k], "samples": HISTORY_POINTS}) for k in keys]}).get("project")
            or {}).get("run")
        if not found:
            raise RuntimeError(f"W&B has no run {run} in {project}")
        series = []
        for k, rows in zip_longest(keys, (found.get("sampledHistory") or [])[:len(keys)]):
            lines = [", ".join(f"{v:.5g}" if isinstance(v := row.get(c), float) else str(v)[:30] for c in ("_step", k))
                     for row in rows or []]
            series.append("\n".join([f"step, {k}", *(lines or ["(no points)"])]))
        hits.append({"run_id": run, "run": _clean(found.get("displayName"), 200),
                     "url": f"https://wandb.ai/{entity}/{project}/runs/{run}", "text": "\n\n".join(series)})
    return {"hits": hits}


# ---------- GitHub ----------
_login: dict = {}


def _github_login() -> str:
    if GITHUB_READ_TOKEN not in _login:
        me = call("github", "get_me", {})
        _login[GITHUB_READ_TOKEN] = _checked(_NAME, me.get("login") if isinstance(me, dict) else "", "GitHub login")
    return _login[GITHUB_READ_TOKEN]


def _my_repo(repo: str) -> tuple[str, str]:
    """(owner, name) of one of the user's own repositories; anyone else's is refused."""
    owner, _, name = repo.strip().strip("/").rpartition("/")
    login = _github_login()
    if owner and owner.lower() != login.lower():
        raise ValueError(f"only {login}'s own repositories can be read here")
    return login, _checked(_NAME, name, "repository")


def _rows(data, key: str) -> list:
    """The list in a result that is a plain list or {key: [...]}."""
    rows = data.get(key) if isinstance(data, dict) else data
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _person(x) -> str:
    return _clean((x.get("login") or x.get("name")) if isinstance(x, dict) else x, 80)


@_tool
def github_activity(kind: str = "repos", repo: str = "", path: str = "", since: str = "",
                    max_results: int = 10) -> dict:
    """List what is in the user's own GitHub repositories, newest first.

    Args:
        kind: repos, commits, issues or pull_requests.
        repo: repository name; needed for everything except repos.
        path: commits only: only those that changed this file or folder.
        since: commits only: only those after this date, e.g. 2026-12-01.
        max_results: items to return (1-20).
    """
    n = _count(max_results)
    if kind == "repos" or not repo:
        found = _rows(call("github", "search_repositories", {
            "query": f"user:{_github_login()} fork:true", "sort": "updated", "order": "desc", "perPage": n}), "items")
        return {"hits": [{"repo": r["name"], "updated": r.get("updated_at"), "private": r.get("private"),
                          "url": f"https://github.com/{_github_login()}/{r['name']}",
                          "text": _clean(r.get("description"), 300)}
                         for r in found if _NAME.fullmatch(str(r.get("name")))][:n]}
    owner, name = _my_repo(repo)
    where, base = {"owner": owner, "repo": name}, f"https://github.com/{owner}/{name}"
    if kind == "commits":
        args = {**where, "perPage": n}
        if path:
            args["path"] = path[:300]
        if since:
            args["since"] = f"{_checked(_DAY, since[:10], 'date')}T00:00:00Z"
        hits = []
        for c in _rows(call("github", "list_commits", args), "commits")[:n]:
            info = c.get("commit") if isinstance(c.get("commit"), dict) else c
            author = info.get("author") if isinstance(info.get("author"), dict) else {}
            if _SHA.fullmatch(str(c.get("sha"))):
                hits.append({"sha": c["sha"][:12], "date": author.get("date"), "author": _person(author),
                             "url": f"{base}/commit/{c['sha']}", "text": _clean(info.get("message"))})
        return {"hits": hits}
    if kind == "issues":
        rows, link = _rows(call("github", "list_issues", {**where, "perPage": n}), "issues"), "issues"
    elif kind == "pull_requests":
        rows, link = _rows(call("github", "list_pull_requests", {**where, "perPage": n, "state": "all"}),
                           "pull_requests"), "pull"
    else:
        raise ValueError("kind must be repos, commits, issues or pull_requests")
    return {"hits": [{"number": r["number"], "title": _clean(r.get("title"), 200), "state": r.get("state"),
                      "merged": r.get("merged_at") or r.get("merged"), "created": r.get("created_at"),
                      "author": _person(r.get("user")), "url": f"{base}/{link}/{r['number']}",
                      "text": _clean(r.get("body"))} for r in rows[:n] if isinstance(r.get("number"), int)]}


@_tool
def github_change(repo: str, commit: str = "", pull_request: int = 0) -> dict:
    """Read one change in the user's own GitHub repository: its message and the files it touched.

    Args:
        repo: repository name.
        commit: a commit sha from github_activity, or
        pull_request: a pull request number.
    """
    owner, name = _my_repo(repo)
    where, base = {"owner": owner, "repo": name}, f"https://github.com/{owner}/{name}"
    if commit:
        sha = _checked(_SHA, commit, "commit")
        data = call("github", "get_commit", {**where, "sha": sha})
        info = (data.get("commit") or data) if isinstance(data, dict) else {}
        files, url, about = _rows(data, "files"), f"{base}/commit/{sha}", info.get("message")
    elif pull_request:
        number = int(pull_request)
        data = call("github", "pull_request_read", {**where, "pullNumber": number, "method": "get"})
        files = _rows(call("github", "pull_request_read", {**where, "pullNumber": number, "method": "get_files",
                                                            "perPage": 50}), "files")
        about = f"{data.get('title')}\n{data.get('body') or ''}" if isinstance(data, dict) else data
        url = f"{base}/pull/{number}"
    else:
        raise ValueError("give a commit or a pull_request")
    listed = [f"{f.get('filename')} +{f.get('additions', 0)} -{f.get('deletions', 0)}" for f in files[:50]]
    return {"hits": [{"repo": name, "url": url, "text": _clean(f"{about}\n\nFiles:\n" + "\n".join(listed), 6000)}]}


# ---------- local git ----------
_repos, _repos_lock = {"at": 0.0, "dirs": {}}, threading.Lock()


def _git(folder: Path, *args: str) -> str:
    """One read-only git command. Settings of the repository that could start a program are switched off,
    and child env is stripped of `.env` secrets."""
    from . import config
    env = config.minimal_subprocess_env({
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
    })
    r = subprocess.run(["git", "--no-pager", "-c", "core.fsmonitor=false", "-c", "log.showSignature=false",
                        "-c", "diff.external=", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
                        "-C", str(folder), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=20, env=env, stdin=subprocess.DEVNULL)
    if r.returncode:
        raise RuntimeError(f"git: {_clean(r.stderr, 200)}")
    return r.stdout


def _local_repos() -> dict:
    """{name: folder} of the git projects in CODE_DIRS and up to two folders below; the list is kept 10 minutes."""
    with _repos_lock:
        if not _repos["dirs"] or time.monotonic() - _repos["at"] > codeindex.FILE_LIST_SECS:
            level, found = [Path(d) for d in CODE_DIRS], {}
            for depth in range(3):
                deeper = []
                for d in level:
                    if (d / ".git").exists():
                        found.setdefault(d.name if d.name not in found else str(d), d)
                    elif depth < 2:
                        deeper += [Path(f) for f in codeindex._list_dir(str(d))[0]]
                level = deeper
            _repos.update(at=time.monotonic(), dirs=found)
        return _repos["dirs"]


def _commits(folder: Path, n: int, *extra: str) -> list:
    out = _git(folder, "log", f"-n{n}", "--no-ext-diff", "--no-textconv", "--date=iso-strict",
               "--pretty=format:%x1e%h%x1f%ad%x1f%an%x1f%B%x1f", *extra)
    rows = [c.split("\x1f") for c in out.split("\x1e") if c.count("\x1f") >= 4]
    return [{"sha": r[0], "date": r[1], "author": _clean(r[2], 80), "text": _clean(f"{r[3].strip()}\n{r[4].strip()}")}
            for r in rows]


def _subjects(folder: Path, filters: list) -> list:
    """[(date, "day sha author: first line")] newest first, unredacted; without filters only recent ones or the last."""
    try:
        out = _git(folder, "log", f"-n{MAX_LOOK}", "--no-ext-diff", "--no-textconv",
                   "--date=iso-strict", "--pretty=format:%ad%x1f%h%x1f%an%x1f%s", *filters)
    except (RuntimeError, OSError, subprocess.SubprocessError):                  # e.g. no commit yet
        return []
    rows = [r.split("\x1f", 3) for r in out.split("\n") if r.count("\x1f") >= 3]
    start = datetime.now(UTC) - timedelta(days=RECENT_DAYS)
    kept = [r for i, r in enumerate(rows) if filters or i == 0 or datetime.fromisoformat(r[0]) > start]
    return [(datetime.fromisoformat(day), f"{day[:10]} {sha} {author[:40]}: {subject[:120]}")
            for day, sha, author, subject in kept]


def _commit_lists(found: dict, period: str) -> dict:
    """One hit per project, the most recently changed one first. To fit LIST_CHARS the oldest commits of the longest
    lists are left out, and counted: an answer must not pass a shortened list off as everything."""
    shown = {name: [line for _, line in rows] for name, rows in found.items()}
    size = sum(len(line) + 1 for lines in shown.values() for line in lines)
    while size > LIST_CHARS and len(longest := max(shown.values(), key=len)) > 1:
        size -= len(longest.pop()) + 1
    hits, cut = [], False
    for name in sorted(found, key=lambda n: found[n][0][0], reverse=True):
        total, lines = len(found[name]), shown[name]
        hits.append({"project": name, "commits": f"{total}{'+' if total >= MAX_LOOK else ''}",
                     "text": codeindex.redact("\n".join(lines))[0]})
        if len(lines) < total or total >= MAX_LOOK:
            cut = hits[-1]["older_not_shown"] = f"{total - len(lines)}{'+' if total >= MAX_LOOK else ''}"
    return {"hits": hits, "note": period + "First lines only; name a project for whole messages." + (
        " Some lists are cut (older_not_shown): the answer must give the full count and say so." if cut else "")}


@_tool
def local_commits(project: str = "", text: str = "", since: str = "", sizes: bool = False,
                  max_results: int = 10) -> dict:
    """Read the git history of the user's projects on this computer, including commits that were never pushed.

    Args:
        project: project folder name. Leave empty for all projects: the first lines of the last 14 days' commits.
        text: only commits whose message contains this text.
        since: only commits after this date, e.g. 2026-12-01.
        sizes: True = also how many files and lines each commit changed (slow; needs a project).
        max_results: with a project: commits to return (1-20).
    """
    repos, n = _local_repos(), _count(max_results)
    extra = ["-i", "--fixed-strings", f"--grep={text[:200]}"] if text else []
    if since:
        extra.append(f"--since={_checked(_DAY, since[:10], 'date')}T00:00:00")
    if not project:
        names = list(repos)[:60]
        with ThreadPoolExecutor(8) as ex:
            found = dict(zip(names, ex.map(lambda name: _subjects(repos[name], extra), names), strict=True))
        return _commit_lists({name: rows for name, rows in found.items() if rows},
                             "" if extra else f"The last {RECENT_DAYS} days, or else the latest commit. ")
    folder = next((d for n, d in repos.items() if n.lower() == project.strip().lower()), None)
    if folder is None:
        raise ValueError(f"no git project named {project[:80]!r}; known: {', '.join(list(repos)[:40])}")
    hits = [{"project": folder.name, **c} for c in _commits(folder, n, *extra, *(["--shortstat"] if sizes else []))]
    return {"hits": hits, **({"note": f"Only the newest {n}: there can be more."} if len(hits) == n else {})}


def tools() -> list:
    """The tools of the sources that are set up."""
    return [*([wandb_runs, wandb_history] if wandb_on() else []),
            *([github_activity, github_change] if github_on() else []), *([local_commits] if git_on() else [])]
