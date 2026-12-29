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