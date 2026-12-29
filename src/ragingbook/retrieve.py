""" Find Chunks Most Relavent to a Question """

from collections.abc import Callable

import numpy as np

from ragingbook.bm25 import BM25
from ragingbook.chunking import Chunk
from ragingbook.llm import embed
from ragingbook.vectors import top_k


MODES = ("bm25", "dense", "hybrid")
DEFAULT_K = 8 # usually all fit in TinyLlama's window
CANDIDATES = 50 # how many research each search contributes to hybrid


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """
    Merge ranked lists of ids, each list adds 1 / (k + rank) to every id it contains
    Only positions are used, because BM25 and cosine scores are on different scales.
    """

    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))



class Retriever:

    def __init__(
            self, 
            chunks: list[Chunk], 
            matrix: np.ndarray, 
            embed_texts: Callable[[list[str]], list[list[float]]] = embed,
        ) -> None:
        self.chunks = chunks
        self.matrix = matrix
        self.embed_texts = embed_texts
        self.bm25 = BM25([chunk.text for chunk in chunks])


    def search(self, question: str, k: int = DEFAULT_K, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs, best first."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        depth = max(k, CANDIDATES) if mode == "hybrid" else k
        rankings: list[list[tuple[int, float]]] = []
        if mode != "dense":
            rankings.append(self.bm25.search(question, depth))
        if mode != "bm25":
            query = self.embed_texts([question])[0]
            rankings.append(top_k(self.matrix, query, depth))
        if mode == "hybrid":
            hits = reciprocal_rank_fusion([[i for i,_ in ranking] for ranking in rankings])
        else:
            hits = rankings[0]

        return [(self.chunks[i], score) for i, score in hits[:k]]

