"""Tests for the prompt, the citation check and the scoring. A fake model replaces TinyLlama."""

import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

from ragingbook import prompt
from ragingbook.chunking import Chunk
from ragingbook.evaluate import check_answer, contains_evidence
from ragingbook.prompt import REFUSAL, answer_question, find_cited_pages, format_source

CHUNK = Chunk(0, ((9, "React library, created by Facebook in 2013"),))
QUESTION = {"id": 1, "pages": [9], "evidence": ["created by Facebook in 2013"]}


def count_words(text: str, path: str | None = None) -> int:
    """Stands in for count_tokens: one token per word."""
    return len(text.split())


def fake_model(reply: str) -> Any:
    """Return a stand-in for stream_chat that always writes `reply`."""

    def stream(messages: list[dict[str, str]], model: str) -> Iterator[dict[str, Any]]:
        yield {"text": reply}
        yield {"done_reason": "stop", "prompt_tokens": 50}

    return stream


def ask(reply: str) -> prompt.Answer:
    with (
        mock.patch.object(prompt, "count_tokens", count_words),
        mock.patch.object(prompt, "stream_chat", fake_model(reply)),
    ):
        return answer_question("Who created React?", [CHUNK])


class PromptTests(unittest.TestCase):
    def test_source_shows_a_page_marker(self) -> None:
        self.assertEqual(format_source(1, CHUNK), "Source 1\n[p. 9] React library, created by Facebook in 2013")

    def test_finds_single_pages_ranges_and_short_ranges(self) -> None:
        self.assertEqual(find_cited_pages("One [p. 35], two [pp. 12-13], three [pp. 134-5]."), [12, 13, 35, 134, 135])

    def test_a_number_outside_a_citation_is_not_a_page(self) -> None:
        self.assertEqual(find_cited_pages("React was created in 2013."), [])

    def test_no_chunks_means_a_refusal_without_asking_the_model(self) -> None:
        answer = answer_question("Who created React?", [])
        self.assertEqual(answer.text, REFUSAL)
        self.assertTrue(answer.refused)

    def test_a_cited_page_that_was_given_is_supported(self) -> None:
        answer = ask("Facebook, in 2013 [p. 9].")
        self.assertEqual(answer.cited_pages, [9])
        self.assertEqual(answer.unsupported_pages, [])

    def test_a_cited_page_that_was_not_given_is_reported(self) -> None:
        answer = ask("Facebook, in 2013 [p. 77].")
        self.assertEqual(answer.unsupported_pages, [77])


class EvaluateTests(unittest.TestCase):
    def test_evidence_matches_despite_case_and_punctuation(self) -> None:
        self.assertTrue(contains_evidence("CREATED by Facebook, in 2013!", QUESTION))
        self.assertFalse(contains_evidence("React is a library.", QUESTION))

    def test_an_answer_passes_only_with_the_right_citation(self) -> None:
        self.assertTrue(check_answer(QUESTION, ask("Facebook, in 2013 [p. 9].")))
        self.assertFalse(check_answer(QUESTION, ask("Facebook, in 2013.")))

    def test_an_unanswerable_question_passes_only_with_a_refusal(self) -> None:
        unanswerable = {"id": 2, "pages": [], "evidence": []}
        self.assertTrue(check_answer(unanswerable, ask(REFUSAL)))
        self.assertFalse(check_answer(unanswerable, ask("It was Google [p. 9].")))


if __name__ == "__main__":
    unittest.main()