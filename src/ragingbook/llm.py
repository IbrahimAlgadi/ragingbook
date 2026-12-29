"""Run the two local models inside this program, with no server.

all-MiniLM-L6-v2 turns text into vectors, and TinyLlama writes the answers. Each model loads
the first time it is needed, so keyword search and the tests work without them.
"""

import os
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:  # only for type hints: the real imports are slow and happen later
    from llama_cpp import Llama
    from sentence_transformers import SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim vectors. fast. strong. CPU + GPU.
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # the exact version we tested

PROJECT = Path(__file__).resolve().parents[2]  # the folder with pyproject.toml and models/
LLM = os.environ.get("RAGINGBOOK_LLM", str(PROJECT / "models" / "tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf"))
CONTEXT_TOKENS = 2048  # TinyLlama's window: the prompt and the answer together
MAX_TOKENS = 256  # the longest answer
TEMPERATURE = 0.0  # always pick the most likely next token, so answers repeat
STOP = ["</s>", "<|user|>"]  # the model stops when it writes one of these


class ModelError(RuntimeError):
    """A local model is missing or failed."""


class TooLongError(ModelError):
    """The prompt and the answer do not fit in the model's window."""


@cache
def load_llm(path: str = LLM) -> "Llama":
    """Load TinyLlama from its GGUF file."""
    if not os.path.isfile(path):
        raise ModelError(
            f"TinyLlama model file not found: {path}. "
            "Download it (see Setup in the README) or set RAGINGBOOK_LLM to the file's path."
        )
    from llama_cpp import Llama  # slow: it loads the llama.cpp library

    try:
        return Llama(model_path=path, n_ctx=CONTEXT_TOKENS, n_gpu_layers=-1, seed=0, verbose=False)
    except (ValueError, RuntimeError) as error:
        raise ModelError(f"Could not load the model {path}: {error}") from error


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


def plain_text(text: str) -> str:
    """Stop text from being read as TinyLlama's own start and end markers."""
    return text.replace("</s>", "< /s>").replace("<s>", "< s>")


def format_prompt(messages: list[dict[str, str]]) -> str:
    """Write the messages in the chat format TinyLlama was trained on."""
    turns = [f"<|{m['role']}|>\n{plain_text(m['content'])}</s>\n" for m in messages]
    return "".join(turns) + "<|assistant|>\n"


def count_tokens(text: str, path: str = LLM) -> int:
    return len(load_llm(path).tokenize(text.encode(), add_bos=False, special=True))


def stream_chat(messages: list[dict[str, str]], model: str = LLM) -> Iterator[dict[str, Any]]:
    """Yield the answer piece by piece, then one last item that says why it stopped."""
    llm = load_llm(model)
    prompt = format_prompt(messages)
    prompt_tokens = count_tokens(prompt, model) + 1  # llama.cpp adds a start token
    if prompt_tokens + MAX_TOKENS > CONTEXT_TOKENS:
        raise TooLongError(
            f"The prompt has {prompt_tokens} tokens, but only {CONTEXT_TOKENS - MAX_TOKENS} fit "
            "with room for the answer. Use a smaller --size or --k, or a shorter question."
        )
    out = llm(prompt, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, stop=STOP, echo=False, stream=True)
    try:
        for chunk in out:
            choice = chunk["choices"][0]
            if choice["text"]:
                yield {"text": choice["text"]}
            if choice["finish_reason"]:
                yield {"done_reason": choice["finish_reason"], "prompt_tokens": prompt_tokens}
    except (ValueError, RuntimeError) as error:
        raise ModelError(f"The model failed while answering: {error}") from error

