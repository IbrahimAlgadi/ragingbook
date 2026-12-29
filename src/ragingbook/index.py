"""Build the index once, save it as plain files, and reuse it."""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ragingbook.chunking import CHUNKERS, Chunk
from ragingbook.llm import EMBED_MODEL, embed
from ragingbook.pdf import extract_pages
from ragingbook.retrieve import Retriever
from ragingbook.vectors import load_matrix, normalize_rows, save_matrix

FORMAT_VERSION = 1  # increase when extraction, chunking, how vectors are made or the file layout changes


@dataclass(frozen=True)
class Settings:
    chunker: str = "words"  # a key of CHUNKERS
    size: int = 100  # words; small enough for several chunks to fit TinyLlama's window
    overlap: int = 20
    embed_model: str = EMBED_MODEL


def file_hash(path: str | Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def index_folder(pdf_hash: str) -> Path:
    home = Path(os.environ.get("RAGINGBOOK_HOME", Path.home() / ".cache" / "ragingbook"))
    return home / pdf_hash[:16]


def read_json(path: Path) -> Any:
    """Return the parsed file, or None if it is missing or damaged."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # ValueError covers bad JSON and bad UTF-8
        return None


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def open_index(
    pdf_path: str,
    settings: Settings | None = None,
    rebuild: bool = False,
    log: Callable[[str], None] = lambda message: None,
) -> Retriever:
    """Return a Retriever for the PDF, building the index only when something changed."""
    settings = settings or Settings()
    pdf_hash = file_hash(pdf_path)
    folder = index_folder(pdf_hash)
    manifest_path = folder / "manifest.json"
    chunks_path = folder / "chunks.json"
    vectors_path = folder / "vectors.npy"
    manifest = {"format": FORMAT_VERSION, "pdf_sha256": pdf_hash, **asdict(settings)}

    if not rebuild and read_json(manifest_path) == manifest:
        saved = read_json(chunks_path)
        matrix = load_matrix(vectors_path)
        if saved and matrix is not None:
            chunks = [Chunk(i, tuple(map(tuple, parts))) for i, parts in enumerate(saved)]
            if len(matrix) == len(chunks):
                log(f"Using the saved index: {len(chunks)} chunks in {folder}")
                return Retriever(chunks, matrix, lambda texts: embed(texts, settings.embed_model))

    log("Extracting text...")
    pages = extract_pages(pdf_path)
    chunks = CHUNKERS[settings.chunker](pages, settings.size, settings.overlap)
    log(f"Embedding {len(chunks)} chunks from {len(pages)} pages...")
    matrix = normalize_rows(embed([chunk.text for chunk in chunks], settings.embed_model))

    # The manifest is removed first and written last, so a half-written index is never used.
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    write_json(chunks_path, [chunk.parts for chunk in chunks])
    save_matrix(vectors_path, matrix)
    write_json(manifest_path, manifest)
    log(f"Saved the index in {folder}")
    return Retriever(chunks, matrix, lambda texts: embed(texts, settings.embed_model))