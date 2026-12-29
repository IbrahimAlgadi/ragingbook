"""Measure retrieval and answers against questions whose answer pages are known."""

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from ragingbook.chunking import Chunk
from ragingbook.prompt import Answer
from ragingbook.retrieve import DEFAULT_K
from ragingbook.text import tokenize

Question = dict[str, Any]  # one entry of golden.json: id, type, question, pages, answer, evidence


def load_golden(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        golden = json.load(file)
    missing = {"document", "sha256", "questions"} - set(golden)
    if missing:
        raise ValueError(f"{path} is missing: {', '.join(sorted(missing))}")
    return golden


def contains_evidence(text: str, question: Question) -> bool:
    """True when the text contains one of the question's evidence phrases.

    Both sides are tokenized first, so case, spacing and punctuation do not matter.
    """
    words = f" {' '.join(tokenize(text))} "
    return any(f" {' '.join(tokenize(phrase))} " in words for phrase in question["evidence"])


def touches_page(chunk: Chunk, question: Question) -> bool:
    """True when the chunk includes text from a page that holds the answer."""
    return bool(set(chunk.pages) & set(question["pages"]))


def first_rank(results: Iterable[bool]) -> int | None:
    """Return the 1-based position of the first true value, or None."""
    return next((rank for rank, found in enumerate(results, start=1) if found), None)


def answerable(questions: list[Question]) -> list[Question]:
    return [question for question in questions if question["pages"]]


def missing_evidence(questions: list[Question], texts: list[str]) -> list[int]:
    """Return the ids of answerable questions whose evidence is in none of the texts."""
    return [
        question["id"]
        for question in answerable(questions)
        if not any(contains_evidence(text, question) for text in texts)
    ]