"""Split pages into chunks that remember which page every word came from."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from ragingbook.pdf import Page

Unit = tuple[list[str], int] # (word, page number)

@dataclass
class Chunk:
    id: int
    parts: tuple[tuple[int, str], ...] #((page_number, text), ...) in reading order

    @property
    def text(self) -> str:
        return " ".join(text for _, text in self.parts)

    @property
    def pages(self) -> list[int]:
        return [page for page,_ in self.parts]


def make_chunk(chunk_id: int, units: list[Unit]) -> Chunk:
    """Build a chunk from (words, page_number) units, merging units on the same page."""
    by_page: dict[int, list[str]] = {}

    for words, page in units:
        by_page.setdefault(page, []).extend(words)

    return Chunk(chunk_id, tuple((page, " ".join(words)) for page,words in by_page.items()))

def check_sizes(size: int, overlap: int) -> None:
    if size < 1:
        raise ValueError(f"Chunk size must be at least 1, not {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"overlap {overlap} must be at least 0 and smaller than size {size}")


def chunk_words(pages: list[Page], size: int = 100, overlap: int = 20) -> list[Chunk]:
    """Baseline: a sliding window of `size` words that ignores sentence boundaries."""
    check_sizes(size, overlap)
    words: list[Unit] = [([word], page.number) for page in pages for word in page.text.split()]
    chunks: list[Chunk] = []

    for start in range(0, len(words), size - overlap):
        chunks.append(make_chunk(len(chunks), words[start : start + size]))
        if start + size >= len(words):
            break

    return chunks

