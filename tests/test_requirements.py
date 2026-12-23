"""requirements.txt lists what the code imports directly."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_langchain_is_pinned_because_llm_imports_it():
    assert "from langchain.chat_models import" in (ROOT / "ml_researcher" / "llm.py").read_text(encoding="utf-8")
    assert re.search(r"^langchain==\d", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.MULTILINE)
