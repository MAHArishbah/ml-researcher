"""Group 3 tests: structural heading breadcrumbs, math/code-aware chunking, NEIGHBOR_HITS=2 default, and
decorator-preserving Python class splitting."""
import docx
import pymupdf

from ml_researcher import codeindex, config, context, readers, store_chroma, tools


def test_markdown_and_docx_and_pdf_structural_breadcrumbs(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "MIN_TEXT", 0)         # synthetic test pages are short: don't call vision OCR

    # 1) Markdown: nested headings tracked; # comments inside fenced code ignored
    md = tmp_path / "notes.md"
    md.write_text(
        "# Chapter 17: Markov Models\n\n"
        "Introductory prose explaining latent state sequences in detail so this chunk easily passes 100 characters.\n\n"
        "```python\n"
        "# not a markdown heading!\n"
        "alpha = forward(obs)\n"
        "```\n\n"
        "## 17.4 Forward-Backward\n\n"
        + ("The forward-backward algorithm computes smoothed marginals in O(MK^2) time. " * 25),
        encoding="utf-8",
    )
    pieces = store_chroma.plain_pieces(md)
    assert len(pieces) >= 2
    assert "not a markdown heading" not in pieces[0][1].get("section", "")
    last_text, last_meta = pieces[-1]
    assert last_meta["section"] == "Chapter 17: Markov Models > 17.4 Forward-Backward"
    embedded = store_chroma.plain_title(md, last_text, last_meta)
    assert embedded.startswith("title: notes.md > Chapter 17: Markov Models > 17.4 Forward-Backward | text: ")
    assert context.embed_text("b.pdf", "body", "doc summary", section="Ch 1") == (
        "title: b.pdf > Ch 1 | context: doc summary | text: body")

    # 2) DOCX: Heading styles build hierarchical breadcrumbs
    dx = tmp_path / "guide.docx"
    doc = docx.Document()
    doc.add_heading("Variational Inference", level=1)
    doc.add_heading("ELBO Derivation", level=2)
    doc.add_paragraph("Applying Jensen's inequality to log marginal likelihood gives the evidence lower bound. " * 3)
    doc.save(str(dx))
    dx_secs = readers.read_sections(dx)
    assert dx_secs[-1][0] == "Variational Inference > ELBO Derivation"

    # 3) PDF with TOC outline
    pdf_toc = tmp_path / "book.pdf"
    pdoc = pymupdf.open()
    p1 = pdoc.new_page()
    p1.insert_text((72, 72), "Chapter 4 Optimization\n" + ("Gradient descent basics. " * 10))
    p2 = pdoc.new_page()
    p2.insert_text((72, 72), "4.2 Natural Gradient\n" + ("Fisher information preconditioning. " * 10))
    pdoc.set_toc([[1, "Ch 4 Optimization", 1], [2, "4.2 Natural Gradient", 2]])
    pdoc.save(str(pdf_toc))
    pdoc.close()
    toc_secs = readers.read_sections(pdf_toc)
    assert [s for s, _ in toc_secs] == ["Ch 4 Optimization", "Ch 4 Optimization > 4.2 Natural Gradient"]

    # 4) PDF without TOC: numbered section lines fallback
    pdf_num = tmp_path / "paper.pdf"
    ndoc = pymupdf.open()
    np1 = ndoc.new_page()
    np1.insert_text((72, 72), "1 Introduction\nBackground text here.\n1.2 Score Matching\nHyvarinen objective.")
    ndoc.save(str(pdf_num))
    ndoc.close()
    num_secs = readers.read_sections(pdf_num)
    assert num_secs[-1][0] == "1 Introduction > 1.2 Score Matching"


def test_math_and_code_blocks_stay_atomic_across_blank_lines_and_long_paragraphs():
    eq = (
        "\\begin{align}\n"
        "\\nabla_\\theta \\log p_\\theta(x) &= -\\nabla_\\theta E_\\theta(x) - \\nabla_\\theta \\log Z_\\theta \\\\\n"
        "\n"
        "&= -\\nabla_\\theta E_\\theta(x) + \\mathbb{E}_{p_\\theta}[\\nabla_\\theta E_\\theta(x)].\n"
        "\\end{align}"
    )
    code = (
        "```python\n"
        "def leapfrog(x, p, eps, grad_U):\n"
        "    p = p - 0.5 * eps * grad_U(x)\n"
        "\n"
        "    x = x + eps * p\n"
        "    return x, p - 0.5 * eps * grad_U(x)\n"
        "```"
    )
    # Surround with >1500 chars of prose without blank lines so _split_long is exercised too
    prose_before = "Hamiltonian Monte Carlo simulates Hamiltonian dynamics in phase space. " * 18
    prose_after = "Symplectic integrators preserve phase-space volume exactly up to numerical precision. " * 10
    text = f"{prose_before} {eq}\n\n{code}\n\n{prose_after}"

    out = list(readers.chunks(text))
    assert any(eq in c for c in out), "display align derivation was sliced across chunks"
    assert any(code in c for c in out), "fenced code block was sliced across chunks"


def test_neighbor_hits_default_is_enabled(monkeypatch):
    assert config.NEIGHBOR_HITS == 2
    captured = {}
    monkeypatch.setattr(tools.vectordb, "count", lambda: 10)
    monkeypatch.setattr(tools.vectordb, "search",
                        lambda q, k, ft, **kw: captured.update(kw) or [{"text": "hit"}])
    res = tools.search_local_notes("fisher information")
    assert res["status"] == "ok" and captured["neighbors"] == 2


def test_large_python_class_preserves_class_and_method_decorators():
    body_pad = "        x = x + 1\n" * 160                       # push class well past CODE_CHUNK (3000 chars)
    src = (
        "from dataclasses import dataclass\n\n"
        "@dataclass(\n"
        "    frozen=True,\n"
        ")\n"
        "class Sampler:\n"
        '    """Langevin sampler configuration."""\n'
        "    step_size: float = 1e-3\n\n"
        "    @property\n"
        "    def scale(self) -> float:\n"
        "        return self.step_size ** 0.5\n\n"
        "    @staticmethod\n"
        "    def run(x):\n"
        f"{body_pad}"
        "        return x\n"
    )
    units = codeindex._python_units(src)
    by_sym = {sym: (line, code) for sym, line, code in units}

    cls_line, cls_code = by_sym["Sampler"]
    assert cls_line == 3
    assert "@dataclass(" in cls_code and "step_size: float = 1e-3" in cls_code
    assert "@property" not in cls_code                            # first method's decorator stays out of class header

    prop_line, prop_code = by_sym["Sampler.scale"]
    assert prop_code.startswith("    @property\n    def scale")
    assert prop_line == 10

    run_line, run_code = by_sym["Sampler.run"]
    assert run_code.startswith("    @staticmethod\n    def run")
    assert run_line == 14
