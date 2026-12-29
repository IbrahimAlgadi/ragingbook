""" Find Chunks Most Relavent to a Question """

from ragingbook.bm25 import BM25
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
