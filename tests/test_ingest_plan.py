"""An unchanged file is never embedded again, and a changed one always is."""
import math
from types import SimpleNamespace

from ml_researcher import ingest


def test_only_new_and_really_changed_files_are_indexed(tmp_path, monkeypatch):
    now = 1787139771.1106687
    stored = {"same": now, "last_digit_up": math.nextafter(now, math.inf), "last_digit_down": math.nextafter(now, 0),
              "edited_1ms_later": now - 0.001, "restored_older": now + 3600}
    files = []
    for name in (*stored, "new"):
        (tmp_path / name).write_text("x")
        files.append({"path": str(tmp_path / name), "mtime": now})
    monkeypatch.setattr(ingest, "STORE", SimpleNamespace(
        indexed_files=lambda: {str(tmp_path / n): t for n, t in stored.items()}))
    state = {"files": files, "roots": [str(tmp_path)]}
    out = ingest.plan(state)
    assert {f["path"].rsplit("/", 1)[-1] for f in out["todo"]} == {"edited_1ms_later", "restored_older", "new"}
    assert out["skipped"] == 3 and out["gone"] == []
    assert len(ingest.plan({**state, "force": True})["todo"]) == 6
