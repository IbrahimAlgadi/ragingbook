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

def evaluate_retrieval(
    search: Callable[[str, int], list[Chunk]],
    questions: list[Question],
    k: int = DEFAULT_K,
) -> dict[str, Any]:
    """Score search(question, k), a function returning ranked chunks.

    hit_rate: share of questions with an evidence phrase in the top k chunks.
    mrr: average of 1 / rank of the first such chunk, counting a miss as 0.
    page_hit_rate: the looser score that only needs the right page. A chunk can share a
    page with the answer without containing it, so this overstates retrieval.
    Questions with no answer in the document are skipped.
    """
    questions = answerable(questions)
    if not questions:
        raise ValueError("The golden set has no answerable questions.")
    ranks: dict[int, int | None] = {}
    page_hits = 0
    by_type: defaultdict[str, list[bool]] = defaultdict(list)
    for question in questions:
        chunks = search(question["question"], k)
        rank = first_rank(contains_evidence(chunk.text, question) for chunk in chunks)
        ranks[question["id"]] = rank
        by_type[question["type"]].append(rank is not None)
        page_hits += any(touches_page(chunk, question) for chunk in chunks)
    return {
        "hit_rate": sum(rank is not None for rank in ranks.values()) / len(ranks),
        "mrr": sum(1 / rank for rank in ranks.values() if rank) / len(ranks),
        "page_hit_rate": page_hits / len(ranks),
        "hits_by_type": {name: f"{sum(hits)}/{len(hits)}" for name, hits in by_type.items()},
        "ranks": ranks,
    }


def check_answer(question: Question, answer: Answer) -> bool:
    """Automatic checks only. They cannot tell whether the wording is correct."""
    if not question["pages"]:
        return answer.refused
    cites_evidence = bool(set(answer.cited_pages) & set(question["pages"]))
    return (
        answer.complete
        and not answer.refused
        and cites_evidence
        and not answer.unsupported_pages
    )