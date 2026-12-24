"""The parallel notes listing finds the same files in the same order as os.walk, links left out."""
import os
from pathlib import Path

import pytest

from ml_researcher import codeindex, ingest, readers


def _one_by_one(root):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in readers.SKIP_DIRS and not d.startswith(".")]
        for f in filenames:
            if Path(f).suffix.lower() in readers.EXTS and not f.startswith("~$") \
                    and not os.path.islink(os.path.join(dirpath, f)):
                yield Path(dirpath) / f


@pytest.fixture
def notes(tmp_path):
    root = tmp_path / "notes"
    for name in ("b/x.pdf", "b/deep/er/y.MD", "a/z.docx", "a/~$z.docx", "a/code.py", ".hidden/n.md", "venv/n.md",
                 "a/node_modules/n.md", "top.md", ".dot.md", "c/one.pptx", "c/two.pdf"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "linked.md").write_text("x")
    try:
        (root / "linked_folder").symlink_to(outside, target_is_directory=True)
        (root / "linked_file.md").symlink_to(outside / "linked.md")
        (root / "broken.md").symlink_to(outside / "gone.md")
    except OSError:
        pass                                             # Windows without the right to make links
    return root


def test_same_files_in_the_same_order(notes):
    got = list(readers.walk(notes))
    assert got == list(_one_by_one(notes)) and len(got) == 7
    assert list(readers.walk(notes / "missing")) == []


@pytest.mark.parametrize("walk", [readers.walk, codeindex.walk])
def test_links_are_never_followed(notes, walk):
    names = {p.name for p in walk(notes)}
    assert "top.md" in names and not names & {"linked_file.md", "linked.md", "broken.md"}


def test_a_file_that_is_gone_is_left_out(notes, monkeypatch):
    monkeypatch.setattr(ingest, "WALK", lambda root: [*readers.walk(root), root / "deleted.md"])
    found = ingest.discover({"roots": [str(notes)]})["files"]
    names = [Path(f["path"]).name for f in found]
    assert "deleted.md" not in names and "broken.md" not in names and "x.pdf" in names
    assert all(f["mtime"] == os.stat(f["path"]).st_mtime for f in found)
