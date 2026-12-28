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

