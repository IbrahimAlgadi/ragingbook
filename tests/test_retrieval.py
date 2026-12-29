"""Tests for chunking, vector search and hybrid search. A fake embedder replaces the model."""

import unittest

from ragingbook.chunking import Chunk, chunk_words
from ragingbook.pdf import Page
from ragingbook.retrieve import Retriever, reciprocal_rank_fusion
from ragingbook.vectors import normalize_rows, top_k


class ChunkingTests(unittest.TestCase):
    def test_chunks_overlap_and_remember_their_pages(self) -> None:
        pages = [Page(1, "a b c d e"), Page(2, "f g h")]
        chunks = chunk_words(pages, size=4, overlap=1)
        self.assertEqual([chunk.text for chunk in chunks], ["a b c d", "d e f g", "g h"])
        self.assertEqual([chunk.pages for chunk in chunks], [[1], [1, 2], [2]])

    def test_overlap_must_be_smaller_than_size(self) -> None:
        with self.assertRaises(ValueError):
            chunk_words([Page(1, "a b c")], size=2, overlap=2)


class VectorTests(unittest.TestCase):
    def test_top_k_returns_the_closest_rows_first(self) -> None:
        matrix = normalize_rows([[1, 0], [0, 1], [1, 1]])
        hits = top_k(matrix, [1, 0], 2)
        self.assertEqual([i for i, _ in hits], [0, 2])
        self.assertAlmostEqual(hits[0][1], 1.0, places=5)


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Two numbers per text: how often it says 'cat' and how often it says 'dog'."""
    return [[float(text.count("cat")), float(text.count("dog"))] for text in texts]


class RetrieveTests(unittest.TestCase):
    def setUp(self) -> None:
        texts = ["the cat sat", "the dog ran", "a cat and a dog"]
        chunks = [Chunk(i, ((1, text),)) for i, text in enumerate(texts)]
        self.retriever = Retriever(chunks, normalize_rows(fake_embed(texts)), fake_embed)

    def test_fusion_puts_an_id_from_both_lists_first(self) -> None:
        merged = reciprocal_rank_fusion([[3, 1, 2], [1, 4]])
        self.assertEqual([i for i, _ in merged], [1, 3, 4, 2])

    def test_every_mode_finds_the_cat_chunk_first(self) -> None:
        for mode in ("bm25", "dense", "hybrid"):
            hits = self.retriever.search("cat", k=2, mode=mode)
            self.assertEqual(hits[0][0].id, 0, mode)

    def test_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.retriever.search("cat", mode="magic")


if __name__ == "__main__":
    unittest.main()