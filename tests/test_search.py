"""Tests for the keyword side: tokenize and BM25. No model is needed."""

import unittest

from ragingbook.bm25 import BM25
from ragingbook.text import tokenize


class TokenizeTests(unittest.TestCase):
    def test_lowercases_and_drops_punctuation(self) -> None:
        self.assertEqual(tokenize("The Singleton, pattern!"), ["the", "singleton", "pattern"])

    def test_empty_text_gives_no_words(self) -> None:
        self.assertEqual(tokenize(""), [])


class BM25Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.bm25 = BM25(["the cat sat", "the dog ran", "cat cat cat and more cat talk"])

    def test_rare_words_score_higher_than_common_ones(self) -> None:
        self.assertGreater(self.bm25.idf("dog"), self.bm25.idf("cat"))

    def test_search_ranks_the_best_match_first(self) -> None:
        hits = self.bm25.search("cat")
        self.assertEqual([i for i, _ in hits], [2, 0])

    def test_unknown_word_finds_nothing(self) -> None:
        self.assertEqual(self.bm25.search("zebra"), [])


if __name__ == "__main__":
    unittest.main()