"""Command line: ragingbook index | search | ask | chat"""

import argparse
import os
import sys

from ragingbook.chunking import CHUNKERS, Chunk
from ragingbook.index import Settings, open_index
from ragingbook.llm import EMBED_MODEL, LLM, MAX_TOKENS, ModelError
from ragingbook.pdf import PdfError
from ragingbook.prompt import answer_question
from ragingbook.retrieve import DEFAULT_K, MODES, Retriever


def log(message: str) -> None:
    """Progress goes to stderr, so answers on stdout can be piped or saved."""
    print(message, file=sys.stderr)


def describe_pages(chunk: Chunk) -> str:
    first, last = chunk.pages[0], chunk.pages[-1]
    return f"p. {first}" if first == last else f"pp. {first}-{last}"


def get_retriever(args: argparse.Namespace) -> Retriever:
    settings = Settings(args.chunker, args.size, args.overlap, args.embed_model)
    return open_index(args.pdf, settings, rebuild=args.rebuild, log=log)


def run_index(args: argparse.Namespace) -> None:
    get_retriever(args)


def run_search(args: argparse.Namespace) -> None:
    hits = get_retriever(args).search(args.question, args.k, args.mode)
    if not hits:
        print("No matches.")
    for rank, (chunk, score) in enumerate(hits, start=1):
        print(f"{rank}. {describe_pages(chunk)}  score {score:.4f}\n   {chunk.text[:200]}...\n")