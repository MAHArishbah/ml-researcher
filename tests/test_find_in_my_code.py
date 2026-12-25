"""Live code search: the files as they are now, no secrets, right line numbers, nothing silently left out."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml_researcher import codeindex, config, tools
from ml_researcher import graph as g
from ml_researcher.guards import call_key

KEY = "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\nDEFghi\n-----END RSA PRIVATE KEY-----"
TOKEN = "ghp_" + "a1B2" * 9


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A folder of 'my code'; write(name, text) adds a file."""
    monkeypatch.setattr(codeindex, "CODE_DIRS", [tmp_path])
    monkeypatch.setattr(codeindex, "_files", {"at": 0.0, "paths": []})

    def write(name: str, text: str):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="")
        return p
    return write


def _found(text: str, **kw) -> list:
    out = tools.find_in_my_code(text, **kw)
    assert out["status"] == "ok"
    return [(h["rel_path"], h["symbol"], h["line"]) for h in out["hits"]]


def test_finds_an_edit_made_after_the_last_search(project):
    p = project("app/model.py", "def old_name():\n    return 1\n")
    assert _found("old_name") == [("app/model.py", "old_name", 1)]
    p.write_text("x = 0\n\ndef new_name():\n    return 1\n", encoding="utf-8")
    assert _found("new_name") == [("app/model.py", "new_name", 3)] and _found("old_name") == []


@pytest.fixture
def listings(monkeypatch):
    """The folders listed so far; age(seconds) makes the saved list of files that much older."""
    walked, walk = [], codeindex.walk
    monkeypatch.setattr(codeindex, "walk", lambda root: walked.append(root) or walk(root))

    def age(seconds: float) -> list:
        codeindex._files["at"] = codeindex.time.monotonic() - seconds
        return walked
    return age


def test_a_file_created_after_the_list_was_made_is_found(project, listings):
    project("a.py", "x = 1\n")
    assert _found("x") == [("a.py", "<module>", 1)]
    project("rope.py", "def apply_rope(x):\n    return x\n")
    assert _found("apply_rope") == [] and len(listings(59)) == 1    # a list this new isn't made again
    assert _found("apply_rope") == [] and len(listings(61)) == 1
    assert _found("apply_rope") == [("rope.py", "apply_rope", 1)] and len(listings(61)) == 2
    assert _found("not_there") == [] and _found("not_there") == [] and len(listings(0)) == 3    # once a minute at most


@pytest.mark.parametrize("new", ["helpers.py", "lib/utils.py"], ids=["renamed", "moved"])
def test_a_renamed_or_moved_file_is_found_at_its_new_place(new, project, listings, tmp_path):
    """Also when another file matches: the missing one shows that the list is out of date."""
    old = project("utils.py", "def clip(x):\n    return x\n")
    project("use.py", "clip(1)\n")
    want = [("utils.py", "clip", 1), ("use.py", "<module>", 1)]
    assert _found("clip") == want
    (tmp_path / new).parent.mkdir(exist_ok=True)
    old.rename(tmp_path / new)
    assert _found("clip") == want[1:] and len(listings(61)) == 1
    assert _found("clip") == [(new, "clip", 1), want[1]] and len(listings(61)) == 2


def test_the_list_is_kept_for_ten_minutes_while_searches_find_something(project, listings):
    project("a.py", "x = 1\n")
    _found("x")
    project("b.py", "x = 2\n")
    assert len(listings(599)) == 1
    assert _found("x") == [("a.py", "<module>", 1)] and len(listings(601)) == 1
    assert _found("x") == [("a.py", "<module>", 1), ("b.py", "<module>", 1)] and len(listings(0)) == 2


def test_hits_carry_path_symbol_and_two_lines_of_context_with_definitions_first(project):
    project("a/use.py", "import m\n\nclass Net:\n    size = 1\n\n    def run(self):\n        a = 1\n"
                        "        return m.apply_rope(a)\n\n\nprint(1)\napply_rope(2)\n")
    p = project("z/m.py", "import os\n\n\n@cached\ndef apply_rope(x):\n    return x\n")
    out = tools.find_in_my_code("apply_rope")
    assert _found("apply_rope") == [("z/m.py", "apply_rope", 5), ("a/use.py", "Net.run", 8),
                                    ("a/use.py", "<module>", 12)]
    assert out["hits"][0] == {"path": str(p), "rel_path": "z/m.py", "name": "m.py", "symbol": "apply_rope", "line": 5,
                              "text": "\n@cached\ndef apply_rope(x):\n    return x\n"}
    assert len(g._source_hits(out)) == 3


def test_never_returns_a_secret_and_line_numbers_still_match(project):
    src = f'before = 1\nKEY = """{KEY}"""\ntoken = "{TOKEN}"\napi_key = "abc123def456ghi7"\nafter_key = 2\n'
    project("conf.py", src)
    project(".env", f"after_key={TOKEN}")
    project("venv/lib.py", "after_key = 3")
    assert _found("after_key") == [("conf.py", "<module>", src.split("\n").index("after_key = 2") + 1)]
    for secret in (TOKEN, "MIIabc", "abc123def456ghi7"):
        assert tools.find_in_my_code(secret, whole_word=False) == {"status": "ok", "hits": [], "total_matches": 0}
    everything = json.dumps([tools.find_in_my_code(t, whole_word=False) for t in ("e", "=", "api_key", "token")])
    assert TOKEN not in everything and "MIIabc" not in everything and "abc123def456ghi7" not in everything


def test_searches_notebook_cells_not_their_json_or_outputs(project):
    cells = [{"cell_type": "markdown", "source": ["# cell_type notes\n"]},
             {"cell_type": "code", "source": ["x = 1\n", "print(\"loss\", x)\n"],
              "outputs": [{"text": ["loss_from_output\n"]}]}]
    project("n.ipynb", json.dumps({"cells": cells, "metadata": {"kernelspec": 1}}))
    assert _found('print("loss"') == [("n.ipynb", "cell 2", 2)]          # quotes are escaped in the raw JSON
    assert _found("loss_from_output") == [] and _found("kernelspec") == []
    assert _found("cell_type") == [("n.ipynb", "cell 1", 1)]
    project("broken.ipynb", "{not json, kernelspec")
    assert _found("kernelspec") == []


def test_capped_results_report_the_true_total_and_every_hit_reaches_the_model(project):
    project("many.py", "\n".join(f"value_{i} = compute_loss({i})  # {'long comment ' * 8}" for i in range(75)))
    out = tools.find_in_my_code("compute_loss")
    assert len(out["hits"]) == 30 and out["total_matches"] == 75
    assert len(tools.find_in_my_code("compute_loss", max_results=4)["hits"]) == 4
    shown, text = g.shown_result(out)
    assert json.loads(text)["total_matches"] == 75 and shown is out            # fits without cutting any hit
    assert all("compute_loss" in h["text"] for h in out["hits"])


def test_text_is_literal_and_whole_words_by_default(project):
    project("a.py", "fit = 1\nfitted = 2\nmodel.fit(x)\nx_t = 1\n" + "z" * 5000 + " needle " + "z" * 5000 + "\n")
    assert [line for *_, line in _found("fit")] == [1, 3]
    assert [line for *_, line in _found("fit", whole_word=False)] == [1, 2, 3]
    assert [line for *_, line in _found(".fit(")] == [3]
    assert _found("(a+)+$") == [] and _found(".*") == []
    [hit] = tools.find_in_my_code("needle")["hits"]
    assert "needle" in hit["text"] and len(hit["text"]) < 400
    assert tools.find_in_my_code("  ")["status"] == "error" == tools.find_in_my_code("a\nb")["status"]


def test_exact_text_identity_and_shared_search_limit():
    key = lambda text: call_key("find_in_my_code", {"text": text})
    assert len({key("x_t"), key("t x"), key("x t"), key("X_t")}) == 4 and key("x_t") == key("x_t")
    assert "find_in_my_code" not in g.READER_TOOLS                      # counts as one of the 3 searches


def test_walk_keeps_its_rules(project, tmp_path):
    keep = [project("a/b/c.py", "x"), project("d.ipynb", "{}")]
    for skipped in ("a/.hidden/x.py", "node_modules/x.js", "my-site-packages-x/y.py", "server.pem", "data.csv",
                    "credentials.json", "~$tmp.md"):
        project(skipped, "x")
    project("big.py", "x" * (codeindex.DEFAULT_MAX_BYTES + 1))
    assert sorted(codeindex.walk(tmp_path)) == sorted(keep)
    assert list(codeindex.walk(tmp_path / "missing")) == []


def test_a_left_out_folder_is_not_searched_or_indexed(project, tmp_path, monkeypatch):
    from ml_researcher import ingest
    scratch = project("app/experiments/try.py", "def draft():\n    pass\n")
    project("other/experiments/kept.py", "def draft():\n    pass\n")          # same folder name, another project
    monkeypatch.setattr(codeindex, "CODE_SKIP_DIRS", [tmp_path / "app" / "experiments"])
    assert _found("draft") == [("other/experiments/kept.py", "draft", 1)]
    monkeypatch.setattr(ingest, "WALK", codeindex.walk)
    monkeypatch.setattr(ingest, "STORE", SimpleNamespace(indexed_files=lambda: {str(scratch): 1.0}))
    state = {"roots": [str(tmp_path)]}
    plan = ingest.plan(state | ingest.discover(state))
    assert plan["gone"] == [str(scratch)] and [Path(f["path"]).name for f in plan["todo"]] == ["kept.py"]


@pytest.mark.skipif("CODE_SKIP_DIRS" in os.environ, reason="set in .env")
def test_only_this_projects_scratch_folder_is_left_out_by_default():
    assert [Path(config.__file__).resolve().parent.parent / "experiments"] == config.CODE_SKIP_DIRS
