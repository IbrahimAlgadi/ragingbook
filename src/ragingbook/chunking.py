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

