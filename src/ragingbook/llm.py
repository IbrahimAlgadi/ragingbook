"""Run the two local models inside this program, with no server.

all-MiniLM-L6-v2 turns text into vectors, and TinyLlama writes the answers. Each model loads
the first time it is needed, so keyword search and the tests work without them.
"""

from functools import cache
from typing import TYPE_CHECKING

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