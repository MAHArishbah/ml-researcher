"""PDF export: names, the dependency-free fallback note, and (when pandoc + XeLaTeX exist) real typesetting."""
import pymupdf
import pytest

from ml_researcher import export

needs_latex = pytest.mark.skipif(not export.AVAILABLE, reason="pandoc + XeLaTeX not installed")


def _text(pdf: bytes) -> str:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return "".join(page.get_text() for page in doc)


def test_file_name_is_safe():
    assert export.file_name("ggn fisher/2", 3) == "ggn-fisher-2-reply-3.pdf"
    assert export.file_name("///", 1) == "conversation-reply-1.pdf"


def test_note_pdf_is_a_valid_pdf():
    pdf = export._note_pdf("PDF export needs pandoc (and) \\ backslashes. " + "long words " * 30)
    assert pdf.startswith(b"%PDF") and "PDF export needs pandoc (and)" in _text(pdf)


def test_missing_tools_give_a_note(monkeypatch):
    monkeypatch.setattr(export, "AVAILABLE", False)
    assert "sudo apt install" in _text(export.to_pdf.__wrapped__("# hi", "t"))


@needs_latex
def test_typesets_math_tables_and_code():
    text = _text(export.to_pdf.__wrapped__(export.SAMPLE, "Self-test"))
    assert "Fisher information" in text and "Natural gradient" in text
    assert "\\mathbb" not in text                                    # math was typeset, not printed raw


@needs_latex
def test_broken_latex_falls_back_to_plain_math():
    text = _text(export.to_pdf.__wrapped__(r"Broken: $\left( x$ and $\frac{a}{$ end", "t"))
    assert "Broken" in text and "end" in text


@needs_latex
def test_raw_latex_is_not_executed():
    text = _text(export.to_pdf.__wrapped__("before \\input{/etc/hostname} after", "t"))
    assert "before" in text and "after" in text


def test_conversation_markdown():
    from langchain_core.messages import AIMessage, HumanMessage
    msgs = [HumanMessage("explain\n\n<attached_image n=1>\nE=mc^2\n</attached_image>",
                         additional_kwargs={"images": ["/x.jpg"], "typed": "explain"}),
            AIMessage("## Core idea\nbody\n### Detail\nmore"), HumanMessage("thanks"), AIMessage("welcome")]
    md = export.conversation_markdown(msgs)
    assert md.startswith("# Question 1\n\nexplain\n\n*(1 image attached; what the model read from it:)*")
    assert "<attached_image n=1>\nE=mc^2" in md
    assert "# Reply 1\n\n#### Core idea\nbody\n##### Detail" in md                # reply headings pushed down
    assert md.endswith("# Question 2\n\nthanks\n\n# Reply 2\n\nwelcome")
    assert export.file_name("my convo") == "my-convo.pdf"
