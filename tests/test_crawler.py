from bs4 import BeautifulSoup

from site2bot.crawler import _extract, _is_crawlable

HTML = """
<html><head><title>Test</title><style>p{color:red}</style></head>
<body>
<nav><p>Navigation menu item that is long enough to pass</p></nav>
<h1>Welcome to the Test Site</h1>
<p>This is the first paragraph with plenty of useful information in it.</p>
<p>short</p>
<ul><li>A list item that is definitely long enough to keep around here.</li></ul>
<script>var x = "this should never appear in extracted text";</script>
<footer><p>Footer text that is long enough but should be removed too.</p></footer>
</body></html>
"""


def test_extract_strips_noise_and_keeps_content():
    blocks = _extract(BeautifulSoup(HTML, "html.parser"))
    joined = " ".join(blocks)
    assert "first paragraph" in joined
    assert "list item" in joined
    assert "## Welcome to the Test Site" in blocks
    assert "Navigation" not in joined
    assert "Footer" not in joined
    assert "never appear" not in joined
    assert "short" not in joined  # below min length


def test_is_crawlable_same_domain_only():
    assert _is_crawlable("https://a.com/page", "a.com")
    assert not _is_crawlable("https://b.com/page", "a.com")
    assert not _is_crawlable("https://a.com/file.pdf", "a.com")
    assert not _is_crawlable("mailto:x@a.com", "a.com")
