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

def normalize_rows(vectors: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product equals cosine similarity."""
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)

def top_k(matrix: np.ndarray, query: Sequence[float] | np.ndarray, k: int = 5) -> list[tuple[int, float]]:
    """The same exact search as one matrix multiplication. Rows must be normalized."""
    scores = matrix @ normalize_rows([query])[0]
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order]

def save_matrix(path: str | Path, matrix: np.ndarray) -> None:
    np.save(path, matrix, allow_pickle=False)


def load_matrix(path: str | Path) -> np.ndarray | None:
    """Return the saved matrix, or None if it is missing or damaged."""
    try:
        return np.load(path, allow_pickle=False)
    except Exception:  # a damaged header can raise almost anything, even SyntaxError
        return None