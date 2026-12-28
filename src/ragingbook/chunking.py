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


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? or the Arabic question mark when followed by a space."""
    return [part for part in re.split(r"(?<=[.!?؟])\s+", text) if part]


def chunk_sentences(pages: list[Page], size: int = 100, overlap: int = 20) -> list[Chunk]:
    """Pack whole sentences into chunks of at most `size` words.

    Each chunk starts by repeating up to `overlap` words of whole sentences from the
    end of the previous one. A sentence longer than `size` is cut.
    """
    check_sizes(size, overlap)
    units: list[Unit] = []
    for page in pages:
        for sentence in split_sentences(page.text):
            words = sentence.split()
            units += [(words[i : i + size], page.number) for i in range(0, len(words), size)]

    chunks: list[Chunk] = []
    current: list[Unit] = []
    count = 0
    for unit in units:
        length = len(unit[0])
        if current and count + length > size:
            chunks.append(make_chunk(len(chunks), current))
            while current and (count > overlap or count + length > size):
                count -= len(current.pop(0)[0])
        current.append(unit)
        count += length
    if current:
        chunks.append(make_chunk(len(chunks), current))
    return chunks


CHUNKERS: dict[str, Callable[..., list[Chunk]]] = {"words": chunk_words, "sentences": chunk_sentences}