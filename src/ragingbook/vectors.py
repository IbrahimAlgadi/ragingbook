"""Vector search. This is the only module that uses numpy."""

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in plain Python: the reference the numpy version is tested against."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0

def top_k_python(
    vectors: Sequence[Sequence[float]], query: Sequence[float], k: int = 5
) -> list[tuple[int, float]]:
    """Exact search in plain Python: compare the query with every vector."""
    scores = [(i, cosine_similarity(vector, query)) for i, vector in enumerate(vectors)]
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:k]

