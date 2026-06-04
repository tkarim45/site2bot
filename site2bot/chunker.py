"""Split crawled pages into overlapping chunks suitable for embedding."""

from __future__ import annotations

from dataclasses import dataclass

from .crawler import Page

_SEPARATORS = ("\n\n", "\n", ". ", "! ", "? ", " ")


@dataclass
class Chunk:
    """A retrievable unit of text with its source URL."""

    text: str
    url: str
    title: str


def _split(text: str, chunk_size: int, overlap: int, _sep_idx: int = 0) -> list[str]:
    """Split `text` on the coarsest separator that fits, descending to finer
    separators for oversized pieces. Every returned chunk is <= chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    if _sep_idx >= len(_SEPARATORS):
        # No separators left — hard split.
        step = max(chunk_size - overlap, 1)
        return [text[i : i + chunk_size] for i in range(0, len(text), step)]

    sep = _SEPARATORS[_sep_idx]
    if sep not in text:
        return _split(text, chunk_size, overlap, _sep_idx + 1)

    chunks: list[str] = []
    current = ""
    for part in text.split(sep):
        if len(part) > chunk_size:
            # Part alone is too big — flush and split it with a finer separator.
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split(part, chunk_size, overlap, _sep_idx + 1))
            continue
        candidate = f"{current}{sep}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            # Carry a tail of the previous chunk as overlap, if it still fits.
            tail = current[-overlap:] if overlap else ""
            with_tail = f"{tail}{sep}{part}"
            current = with_tail if len(with_tail) <= chunk_size else part
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[Page], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Join each page's blocks and split into overlapping chunks.

    Joining blocks per-page (rather than chunking block-by-block) keeps short
    related lines together, which retrieves far better than isolated fragments.
    """
    chunks: list[Chunk] = []
    for page in pages:
        text = "\n".join(page.blocks)
        for piece in _split(text, chunk_size, overlap):
            piece = piece.strip()
            if len(piece) >= 40:
                chunks.append(Chunk(text=piece, url=page.url, title=page.title))
    return chunks
