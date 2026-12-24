"""Link and query guards: only links a tool returned may appear in a reply; query relaxation isn't blocked."""
from types import SimpleNamespace

import pytest

from ml_researcher import websearch
from ml_researcher.guards import call_key, filter_urls, find_urls, norm_url, source_urls


def test_norm_url_ignores_cosmetics():
    assert norm_url("https://www.arxiv.org/pdf/2401.12345v2.pdf") == norm_url("http://arxiv.org/abs/2401.12345")
    assert norm_url("https://youtu.be/abc_1") == norm_url("https://youtube.com/watch?v=abc_1")
    assert norm_url("https://github.com/a/b/") == "github.com/a/b"


def test_source_urls_only_from_url_fields():
    result = {"papers": [{"url": "https://arxiv.org/abs/1", "abstract": "see https://evil.example"}]}
    assert source_urls(result) == ["https://arxiv.org/abs/1"]


def test_filter_urls_keeps_allowed_and_children():
    text = ("[paper](https://arxiv.org/abs/1v3) and https://github.com/a/b/blob/main/x.py "
            "but not [bad](https://evil.example) or https://evil.example/page.")
    out, removed = filter_urls(text, ["https://arxiv.org/abs/1", "https://github.com/a/b"])
    assert "[paper](https://arxiv.org/abs/1v3)" in out
    assert "https://github.com/a/b/blob/main/x.py" in out
    assert "evil" not in out and "bad" in out and "[link removed]." in out
    assert removed == ["https://evil.example", "https://evil.example/page"]


def test_filter_urls_bare_domain_does_not_allow_whole_site():
    text = ("root https://huggingface.co and repo https://huggingface.co/org/model/blob/main/README.md "
            "but not https://huggingface.co/evil/repo or https://github.com/other/repo")
    out, removed = filter_urls(text, ["https://huggingface.co", "https://github.com/blog",
                                      "https://huggingface.co/org/model"])
    assert "https://huggingface.co " in out
    assert "https://huggingface.co/org/model/blob/main/README.md" in out
    assert removed == ["https://huggingface.co/evil/repo", "https://github.com/other/repo"]


def test_structured_call_key_allows_quote_relaxation():
    quoted = call_key("arxiv_search", {"query": 'ti:"flow matching" AND ti:"diffusion"'})
    reordered = call_key("arxiv_search", {"query": 'ti:"Diffusion"   and   ti:"Flow Matching"'})
    unquoted = call_key("arxiv_search", {"query": "ti:flow ti:matching AND ti:diffusion"})
    assert quoted == reordered
    assert quoted != unquoted
    # bag-of-words tools still collapse punctuation and word order
    assert (call_key("search_local_notes", {"query": "Flow matching, ODE"})
            == call_key("search_local_notes", {"query": "ode flow-matching"}))


def test_websearch_resolve_checks_redirect_host(monkeypatch):
    # direct allow-listed URLs need no network lookup
    assert websearch._resolve("https://arxiv.org/abs/2401.12345") == "https://arxiv.org/abs/2401.12345"
    # untrusted / non-https / private URLs are refused without calling requests.get
    assert websearch._resolve("http://127.0.0.1:8080/secret") is None
    assert websearch._resolve("https://evil.example/redirect") is None

    class FakeResp:
        def __init__(self):
            self.status_code = 302
            self.headers = {"Location": "https://openreview.net/forum?id=abc"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    calls = []
    monkeypatch.setattr(websearch.requests, "get",
                        lambda url, **kw: calls.append((url, kw)) or SimpleNamespace() if not kw.get("stream")
                        else (calls.append((url, kw)) or FakeResp()))
    redir = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/xyz"
    assert websearch._resolve(redir) == "https://openreview.net/forum?id=abc"
    assert len(calls) == 1 and calls[0][1]["stream"] is True and calls[0][1]["allow_redirects"] is False


def test_find_urls():
    # a trailing comma is kept here; norm_url strips it when links are compared
    assert find_urls("a https://x.org/y, b (see https://z.io/p).") == ["https://x.org/y,", "https://z.io/p"]
    assert norm_url("https://x.org/y,") == norm_url("https://x.org/y")
    assert find_urls(None) == []


@pytest.mark.parametrize("text", [
    "![a](https://evil.example/p?d=1)", "![a](HTTPS://evil.example/p)", "![a](//evil.example/p)",
    "![a](https&#58;//evil.example/p)", "![a](\\/\\/evil.example/p)", "![a](/\\evil.example/p)",
    "![a](https:evil.example/p)", '![a]( <//evil.example/p> "t")', "![a [b] c](//evil.example/p)",
    "[![a](//evil.example/p)](//evil.example/q)", "![a][r]\n\n[r]: //evil.example/p", "> [r]: HTTPS://evil.example/p",
])
def test_filter_urls_removes_every_spelling_of_an_unknown_address(text):
    out, removed = filter_urls(text, ["https://arxiv.org/abs/1"])
    assert "evil" not in out and removed


def test_filter_urls_turns_an_allowed_image_into_a_link():
    out, removed = filter_urls("![fig](https://github.com/a/b/fig.png?d=1)", ["https://github.com/a/b"])
    assert (out, removed) == ("[fig](https://github.com/a/b/fig.png?d=1)", [])


def test_filter_urls_leaves_code_and_relative_links_alone():
    text = "`f[i](x)` and vec![1](2), a[0](//) [local](docs/a.md) [top](#top)\n[paper](https://arxiv.org/abs/1 \"t\")"
    assert filter_urls(text, ["https://arxiv.org/abs/1"]) == (text, [])


@pytest.mark.parametrize("url", ["https://evil.example\\.arxiv.org/x", "https://me@sub.arxiv.org/x",
                                 "https://evil.example\uff0f.arxiv.org/x", "https://[arxiv.org/x"])
def test_websearch_refuses_malformed_hosts(url):
    assert not websearch._allowed(url, {"arxiv.org"})
    assert websearch._allowed("https://www.arxiv.org/abs/1", {"arxiv.org"})
