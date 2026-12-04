"""render.to_streamlit_md: math delimiters, currency, code untouched."""
import pytest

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
