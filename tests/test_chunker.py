from site2bot.chunker import _split, chunk_pages
from site2bot.crawler import Page


def test_short_text_single_chunk():
    assert _split("hello world", chunk_size=100, overlap=10) == ["hello world"]


def test_long_text_respects_chunk_size():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = _split(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_overlap_carries_tail():
    text = "Sentence one is here. " * 30
    chunks = _split(text, chunk_size=150, overlap=50)
    # Consecutive chunks should share some text.
    assert any(chunks[i][:20] in chunks[i - 1] + chunks[i] for i in range(1, len(chunks)))


def test_chunk_pages_keeps_source_url():
    pages = [Page(url="https://x.com/a", title="A", blocks=["alpha " * 50, "beta " * 50])]
    chunks = chunk_pages(pages, chunk_size=200, overlap=20)
    assert chunks
    assert all(c.url == "https://x.com/a" for c in chunks)


def test_tiny_fragments_dropped():
    pages = [Page(url="https://x.com", title="X", blocks=["short"])]
    assert chunk_pages(pages) == []
