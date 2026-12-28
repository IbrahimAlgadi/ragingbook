"""Run the two local models inside this program, with no server.

all-MiniLM-L6-v2 turns text into vectors, and TinyLlama writes the answers. Each model loads
the first time it is needed, so keyword search and the tests work without them.
"""

from functools import cache
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:  # only for type hints: the real import is slow and happens later
    from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim vectors. fast. strong. CPU + GPU.
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # the exact version we tested


class ModelError(RuntimeError):
    """A local model is missing or failed."""


@cache
def load_embedder(model: str = EMBED_MODEL) -> "SentenceTransformer":
    """Load the embedding model from the local Hugging Face cache, never from the internet."""
    from sentence_transformers import SentenceTransformer  # slow: it imports PyTorch
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()  # keep the "Loading weights" bar out of the output
    revision = EMBED_REVISION if model == EMBED_MODEL else None
    try:
        return SentenceTransformer(model, revision=revision, local_files_only=True)
    except OSError as error:
        raise ModelError(
            f"The embedding model {model} is not downloaded. See Setup in the README."
        ) from error

def split_for_embedding(text: str, tokenizer: Any, max_tokens: int) -> list[tuple[str, int]]:
    """Split text into pieces of whole words that each fit the embedding model.

    Return (piece, number of tokens) pairs. Two of the model's tokens mark the start and end
    of every text. A single word longer than the whole limit still gets its own piece, and
    the model cuts that piece.
    """
    words = text.split()
    if not words:
        return [(text, 0)]
    limit = max_tokens - 2
    sizes = [len(ids) for ids in tokenizer(words, add_special_tokens=False)["input_ids"]]
    pieces: list[tuple[str, int]] = []
    current: list[str] = []
    used = 0
    for word, size in zip(words, sizes, strict=True):
        if current and used + size > limit:
            pieces.append((" ".join(current), used))
            current, used = [], 0
        current.append(word)
        used += size
    pieces.append((" ".join(current), used))
    return pieces

def embed(texts: list[str], model: str = EMBED_MODEL, batch_size: int = 32) -> list[list[float]]:
    """Return one vector per text.

    The model would silently ignore the end of a long text (for all-MiniLM-L6-v2, after 256
    tokens), so a long text is split into pieces that fit. Its vector is the average of
    their vectors, weighted by their number of tokens, so a short last piece counts less.
    """
    embedder = load_embedder(model)
    pieces: list[str] = []
    owners: list[int] = []
    weights: list[int] = []
    for number, text in enumerate(texts):
        for piece, size in split_for_embedding(text, embedder.tokenizer, embedder.max_seq_length):
            pieces.append(piece)
            owners.append(number)
            weights.append(max(size, 1))
    piece_vectors = embedder.encode(pieces, batch_size=batch_size, normalize_embeddings=True)
    vectors: list[list[float] | None] = [None] * len(texts)
    totals = [0] * len(texts)
    for number, vector, weight in zip(owners, piece_vectors.tolist(), weights, strict=True):
        weighted = [value * weight for value in vector]
        if vectors[number] is None:
            vectors[number] = weighted
        else:
            vectors[number] = [a + b for a, b in zip(vectors[number], weighted, strict=True)]
        totals[number] += weight
    return [[value / total for value in vector] for vector, total in zip(vectors, totals)]
