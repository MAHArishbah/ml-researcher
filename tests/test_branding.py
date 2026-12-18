"""Tests for Residual SVG logo assets, browser tab titles, and page rendering."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"


def test_logo_svg_assets_exist_and_safe():
    for fname in ("residual_logo.svg", "residual_logo_light.svg", "residual_icon.svg"):
        path = ASSETS / fname
        assert path.is_file(), f"Missing logo asset: {path}"
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        assert "<svg" in lower and "</svg>" in lower
        assert "<script" not in lower
        assert "href=" not in lower
        assert "@import" not in lower
    for wordmark in ("residual_logo.svg", "residual_logo_light.svg"):
        assert "Residual" in (ASSETS / wordmark).read_text(encoding="utf-8")


def test_page_tab_titles():
    from app_pages.shared import page_tab_title

    assert page_tab_title("Researcher") == "Residual"
    assert page_tab_title("Agents") == "Residual · Agents"
    assert page_tab_title("Nightly Lab") == "Residual · Nightly Lab"
    assert page_tab_title("Review") == "Residual · Review"
    assert page_tab_title("Dashboard") == "Residual · Dashboard"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_ui_entrypoint_renders_in_both_themes(tmp_path, monkeypatch, theme):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    import ml_researcher.config as cfg
    from ml_researcher import lab, lab_sandbox, memory, vectordb

    monkeypatch.setattr(shared, "PREFS_FILE", tmp_path / "ui_prefs.json")
    shared.save_theme(theme)
    monkeypatch.setattr(cfg, "CHECKPOINT_DB", tmp_path / "cp.sqlite")
    monkeypatch.setattr(shared, "CHECKPOINT_DB", tmp_path / "cp.sqlite")
    monkeypatch.setattr(cfg, "STT_ENABLED", False)
    monkeypatch.setattr(vectordb, "count", lambda: 5)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])
    monkeypatch.setattr(lab, "_conn", lab.connect(tmp_path / "lab.sqlite"))
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "ok"))

    shared.backend.clear()
    try:
        at = AppTest.from_file(str(ROOT / "ui.py"), default_timeout=45).run()
        assert not at.exception, f"ui.py failed in {theme} theme: {at.exception}"
        # Duplicate sidebar st.title("🔬 Residual") was removed; st.logo handles sidebar branding
        assert not any("Residual" in t.value for t in at.title)
    finally:
        shared.backend.clear()


def test_all_five_pages_render_cleanly(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    import ml_researcher.config as cfg
    from ml_researcher import jobs, lab, lab_sandbox, log_data, memory, study, vectordb

    monkeypatch.setattr(shared, "PREFS_FILE", tmp_path / "ui_prefs.json")
    monkeypatch.setattr(cfg, "CHECKPOINT_DB", tmp_path / "cp.sqlite")
    monkeypatch.setattr(shared, "CHECKPOINT_DB", tmp_path / "cp.sqlite")
    monkeypatch.setattr(cfg, "STT_ENABLED", False)
    monkeypatch.setattr(vectordb, "count", lambda: 5)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])
    monkeypatch.setattr(jobs, "_conn", jobs.connect(tmp_path / "jobs.sqlite"))
    monkeypatch.setattr(study, "_conn", study.connect(tmp_path / "study.sqlite"))
    monkeypatch.setattr(lab, "_conn", lab.connect(tmp_path / "lab.sqlite"))
    monkeypatch.setattr(lab_sandbox, "sandbox_ready", lambda t=None: (True, "ok"))
    log_path = tmp_path / "agent.jsonl"
    log_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(log_data, "LOG_FILE", log_path)
    log_data.reset_cache()
    shared.backend.clear()

    try:
        for page_name in ("researcher.py", "agents.py", "lab.py", "review.py", "dashboard.py"):
            at = AppTest.from_file(str(ROOT / "app_pages" / page_name), default_timeout=45).run()
            assert not at.exception, f"{page_name} raised: {at.exception}"
    finally:
        shared.backend.clear()
