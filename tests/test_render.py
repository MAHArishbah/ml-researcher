"""render.to_streamlit_md and render.found_line: math delimiters, expandable researcher sources, XSS safety."""
import sqlite3
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from ml_researcher.render import FOUND_SOURCES_CSS, found_line, no_images, short_url
from ml_researcher.render import to_streamlit_md as md


@pytest.mark.parametrize("src, expected", [
    ("$a$ and $b$", "$a$ and $b$"),
    (r"inline \(x^2\) here", "inline $x^2$ here"),
    ("costs $5 and $10", r"costs \$5 and \$10"),                       # currency stays literal
    ("costs $5 and\nthen $10 more", "costs \\$5 and\nthen \\$10 more"),
    ("is $F = a\n+ b$, ok", "is $F = a + b$, ok"),                      # inline math may wrap one line
    ("a $x\n\ny$ b", "a \\$x\n\ny\\$ b"),                               # ...but never across a paragraph
    ("$|x|$", r"$\vert x\vert $"),                                     # "|" would split a table cell
    ("~approx", r"\~approx"),                                          # ~ is not strikethrough
])
def test_inline(src, expected):
    assert md(src) == expected


def test_display_forms_become_dollars():
    assert md(r"see \[ E = mc^2 \] now") == "see\n\n$$\nE = mc^2\n$$\n\nnow"
    out = md("x\n\\begin{align}a &= b\\end{align}\ny")
    assert "$$\n\\begin{align}a &= b\\end{align}\n$$" in out


def test_code_is_untouched():
    src = "```python\nprice = '$5'  # $x$\n```\nand `$y$`"
    assert md(src) == src


def test_escaped_dollar_stays():
    assert md(r"price \$3") == r"price \$3"


def test_short_url_strips_scheme_www_and_truncates():
    assert short_url("https://www.github.com/karpathy/nanoGPT/") == "github.com/karpathy/nanoGPT"
    long_u = "https://arxiv.org/abs/" + "1234567890" * 8
    assert len(short_url(long_u)) == 60


def test_found_line_empty_and_up_to_four_sources():
    assert found_line("github_researcher", {}) == ""
    assert found_line("github_researcher", {"links": [], "files": []}) == ""

    out = found_line(
        "github_researcher",
        {
            "links": ["https://github.com/a/one", "https://arxiv.org/abs/2010.11929"],
            "files": ["notes.pdf", "vit/model.py :: Block"],
        },
    )
    assert 'class="mlr-found"' in out
    assert 'href="https://github.com/a/one"' in out
    assert 'target="_blank" rel="noopener noreferrer">github.com/a/one</a>' in out
    assert 'href="https://arxiv.org/abs/2010.11929"' in out
    assert "<code>notes.pdf</code>" in out
    assert "<code>vit/model.py :: Block</code>" in out
    assert "<details" not in out
    assert "more" not in out


def test_found_line_more_than_four_sources_is_expandable():
    repos = [
        "https://github.com/s-chh/PyTorch-Scratch-Vision-Transformer-ViT",
        "https://github.com/omihub777/ViT-CIFAR",
        "https://github.com/MikhailKravets/vision_transformer",
        "https://github.com/BorealisAI/efficient-vit-training",
        "https://github.com/karpathy/nanoGPT",
    ]
    out = found_line("github_researcher", {"links": repos})
    before_details, details_part = out.split('<details class="mlr-more">', 1)

    for r in repos[:4]:
        assert f'href="{r}"' in before_details
    assert "karpathy/nanoGPT" not in before_details

    assert '<summary class="mlr-more-btn"' in details_part
    assert '<span class="mlr-more-closed">+1 more</span>' in details_part
    assert '<span class="mlr-more-open">Show less</span>' in details_part
    assert '<div class="mlr-more-list">' in details_part
    assert 'href="https://github.com/karpathy/nanoGPT"' in details_part
    assert ">github.com/karpathy/nanoGPT</a>" in details_part

    # Mixed links + multiple extra local files (+3 more)
    mixed = found_line(
        "code_researcher",
        {
            "links": repos[:3],
            "files": ["a.py :: f1", "b.py :: f2", "c.py :: f3", "lecture.pdf"],
        },
    )
    head, tail = mixed.split('<details class="mlr-more">', 1)
    assert "<code>a.py :: f1</code>" in head
    assert "+3 more" in tail
    assert "<code>b.py :: f2</code>" in tail
    assert "<code>c.py :: f3</code>" in tail
    assert "<code>lecture.pdf</code>" in tail


def test_found_line_escapes_html_and_blocks_unsafe_schemes():
    out = found_line(
        "web_researcher",
        {
            "links": [
                'https://example.com/q?a=1&b="<script>alert(1)</script>',
                "javascript:alert(document.cookie)",
                "https://example.com/2",
                "https://example.com/3",
                "https://example.com/4",
            ],
            "files": ["pkg/train.py :: <lambda>", '<img src=x onerror="alert(1)">.pdf'],
        },
    )
    assert "<script>" not in out
    assert 'onerror="alert(1)"' not in out
    assert 'href="javascript:' not in out
    assert "<span>javascript:alert(document.cookie)</span>" in out
    assert "<code>pkg/train.py :: &lt;lambda&gt;</code>" in out
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;.pdf" in out
    assert "+3 more" in out


def test_streamlit_status_renders_expandable_sources_html():
    from streamlit.testing.v1 import AppTest

    def status_app():
        import streamlit as st

        from ml_researcher.render import FOUND_SOURCES_CSS, found_line

        st.html(FOUND_SOURCES_CSS)
        status = st.status("Working…", expanded=True)
        status.write("✓ Searched GitHub")
        line = found_line(
            "github_researcher",
            {
                "links": [
                    "https://github.com/s-chh/PyTorch-Scratch-Vision-Transformer-ViT",
                    "https://github.com/omihub777/ViT-CIFAR",
                    "https://github.com/MikhailKravets/vision_transformer",
                    "https://github.com/BorealisAI/efficient-vit-training",
                    "https://github.com/karpathy/nanoGPT",
                ],
                "files": ["nanogpt/model.py :: CausalSelfAttention"],
            },
        )
        if line:
            status.html(line)
        empty = found_line("notes_researcher", {})
        if empty:
            status.html(empty)

    at = AppTest.from_function(status_app, default_timeout=20).run()
    assert not at.exception, f"AppTest raised: {at.exception}"
    html_bodies = "\n".join(el.proto.body for el in at.get("html"))
    assert '<details class="mlr-more">' in html_bodies
    assert "+2 more" in html_bodies
    assert "Show less" in html_bodies
    assert 'href="https://github.com/karpathy/nanoGPT"' in html_bodies
    assert "<code>nanogpt/model.py :: CausalSelfAttention</code>" in html_bodies


def test_researcher_page_live_turn_streams_expandable_sources(tmp_path, monkeypatch):
    """Drive a full chat_turn on app_pages/researcher.py where a researcher emits >4 sources,
    verifying status.html(found_line(...)) executes cleanly during streaming and the turn saves."""
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared
    from ml_researcher import graph as g
    from ml_researcher import memory, runner, vectordb

    db_path = tmp_path / "live_turn_checkpoints.sqlite"
    monkeypatch.setattr(shared, "CHECKPOINT_DB", db_path)
    shared.backend.clear()
    monkeypatch.setattr(vectordb, "count", lambda: 12)
    monkeypatch.setattr(vectordb, "indexed_files", lambda: {})
    monkeypatch.setattr(memory, "profile", lambda: {})
    monkeypatch.setattr(memory, "all_memories", lambda: [])

    streamed_sources = []
    five_repos = [
        "https://github.com/s-chh/PyTorch-Scratch-Vision-Transformer-ViT",
        "https://github.com/omihub777/ViT-CIFAR",
        "https://github.com/MikhailKravets/vision_transformer",
        "https://github.com/BorealisAI/efficient-vit-training",
        "https://github.com/karpathy/nanoGPT",
    ]

    def fake_run_turn(turn_graph, thread_id, prompt, on_step=None, on_token=None, should_stop=None,
                      on_notice=None, images=None, on_sources=None, files=None):
        if on_step:
            on_step("router", "ok")
            on_step("github_researcher", "ok")
        if on_sources:
            found = {"links": five_repos, "files": ["vit.py :: PatchEmbed"]}
            streamed_sources.append(found_line("github_researcher", found))
            on_sources("github_researcher", found)
        reply_text = "## Study brief\nCompared ViT and nanoGPT implementations."
        if on_token:
            on_token(reply_text)
        if on_step:
            on_step("synthesizer", "ok")
        turn_graph.update_state(
            {"configurable": {"thread_id": thread_id}},
            {"messages": [HumanMessage(prompt), AIMessage(reply_text)]},
        )
        return reply_text

    # Patch runner.run_turn before AppTest loads app_pages/researcher.py (which imports run_turn from runner)
    monkeypatch.setattr(runner, "run_turn", fake_run_turn)

    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    _ = g.build_graph(checkpointer=SqliteSaver(conn))
    conn.close()

    page_script = Path(__file__).resolve().parent.parent / "app_pages" / "researcher.py"
    try:
        assert ".mlr-more" in FOUND_SOURCES_CSS
        at = AppTest.from_file(page_script, default_timeout=30).run()
        assert not at.exception, f"Initial render failed: {at.exception}"

        at = at.chat_input[0].set_value("revise the vit and nano gpt code").run()
        assert not at.exception, f"Live turn with +2 more sources failed: {at.exception}"
        assert len(streamed_sources) == 1
        assert "+2 more" in streamed_sources[0]
        assert 'href="https://github.com/karpathy/nanoGPT"' in streamed_sources[0]
        assert "<code>vit.py :: PatchEmbed</code>" in streamed_sources[0]
        md_all = "\n".join(m.value for m in at.markdown)
        assert "Compared ViT and nanoGPT implementations." in md_all
    finally:
        shared.backend.clear()


def test_dark_light_theme_toggle_persists_and_switches_streamlit_config(tmp_path, monkeypatch):
    """Clicking the sidebar theme toggle switches Streamlit's native theme.base dark <-> light
    and persists the choice in ui_prefs.json across sessions."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import app_pages.shared as shared

    prev_base = st.get_option("theme.base")
    prefs_path = tmp_path / "ui_prefs.json"
    monkeypatch.setattr(shared, "PREFS_FILE", prefs_path)
    st._config.set_option("theme.base", "dark")

    def theme_app():
        from app_pages.shared import theme_toggle
        theme_toggle()

    try:
        assert shared.load_theme() is None
        with pytest.raises(ValueError, match="theme must be one of"):
            shared.save_theme("sepia")

        at = AppTest.from_function(theme_app, default_timeout=20).run()
        assert not at.exception
        assert at.sidebar.button(key="toggle_theme").label == "☀️ Light mode"
        assert st.get_option("theme.base") == "dark"

        # Click -> switch to Light mode and persist
        at = at.sidebar.button(key="toggle_theme").click().run()
        assert not at.exception
        assert at.sidebar.button(key="toggle_theme").label == "🌙 Dark mode"
        assert st.get_option("theme.base") == "light"
        assert shared.load_theme() == "light"

        # Fresh session with theme.base reset to None automatically restores saved Light mode
        st._config.set_option("theme.base", None)
        at2 = AppTest.from_function(theme_app, default_timeout=20).run()
        assert not at2.exception
        assert at2.sidebar.button(key="toggle_theme").label == "🌙 Dark mode"
        assert st.get_option("theme.base") == "light"

        # Click again -> switch back to Dark mode and persist
        at2 = at2.sidebar.button(key="toggle_theme").click().run()
        assert not at2.exception
        assert at2.sidebar.button(key="toggle_theme").label == "☀️ Light mode"
        assert st.get_option("theme.base") == "dark"
        assert shared.load_theme() == "dark"
    finally:
        st._config.set_option("theme.base", prev_base)


@pytest.mark.parametrize("text", [
    "![a](https://x.example/p)", "![a][r]\n\n[r]: //x.example/p", "`` ` `` ![a](//x.example/p)",
    "```\nopen fence ![a](//x.example/p)", "$x$![a](//x.example/p)", "[![a](//x.example/p)](//x.example/q)",
])
def test_images_never_render_in_the_app(text):
    assert "![" not in md(text) and "![" not in no_images(text)
    assert "![" in md(text, images=True)               # the PDF export stages the app's own illustrations itself


def test_prompt_history_script_survives_dompurify_safe_for_xml():
    """Prompts containing math like `F<d`, HTML tags, or `</script>` must never trigger DOMPurify's
    SAFE_FOR_XML `/<[/\\w!]/` check (which otherwise deletes the entire <script> tag in Streamlit st.html)."""
    import ast
    import json
    import re

    src = (Path(__file__).resolve().parent.parent / "app_pages" / "researcher.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: dict = {"json": json}
    for node in tree.body:
        is_fn = isinstance(node, ast.FunctionDef) and node.name == "_js_json"
        is_js = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PROMPT_HISTORY_JS" for t in node.targets
        )
        if is_fn or is_js:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "researcher.py", "exec"), ns)

    tricky = ["Why is F<d unable to resolve superposition?", "</script><img onerror=1>", "<!-- x & y > z -->"]
    rendered = ns["PROMPT_HISTORY_JS"] % ns["_js_json"](tricky)
    m = re.search(r"<script[^>]*>(.*?)</script>", rendered, re.S)
    assert m is not None
    # DOMPurify's SAFE_FOR_XML regex `ze = /<[/\w!]/g` strips any element whose textContent matches it
    assert not re.search(r"<[/\w!]", m.group(1)), f"DOMPurify would strip script: {re.findall(r'<[/\\w!]', m.group(1))}"
    assert json.loads(ns["_js_json"](tricky)) == tricky
