"""Link guards: only links a tool returned may appear in a reply."""
from ml_researcher.guards import filter_urls, find_urls, norm_url, source_urls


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


def test_find_urls():
    # a trailing comma is kept here; norm_url strips it when links are compared
    assert find_urls("a https://x.org/y, b (see https://z.io/p).") == ["https://x.org/y,", "https://z.io/p"]
    assert norm_url("https://x.org/y,") == norm_url("https://x.org/y")
    assert find_urls(None) == []
