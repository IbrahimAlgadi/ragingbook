"""Command line: ragingbook index | search | ask | chat"""

import argparse
import os
import sys
from collections.abc import Callable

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

def positive_int(text: str) -> int:
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def non_blank(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("must not be blank")
    return text


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("pdf", help="path to the PDF")
    common.add_argument("--chunker", choices=CHUNKERS, default=Settings.chunker)
    common.add_argument("--size", type=int, default=Settings.size, help="words per chunk")
    common.add_argument("--overlap", type=int, default=Settings.overlap, help="repeated words")
    common.add_argument("--embed-model", default=EMBED_MODEL)
    common.add_argument("--rebuild", action="store_true", help="embed the document again")

    search = argparse.ArgumentParser(add_help=False)
    search.add_argument("--k", type=positive_int, default=DEFAULT_K, help="chunks to retrieve")
    search.add_argument("--mode", choices=MODES, default="hybrid")

    parser = argparse.ArgumentParser(prog="ragingbook", description="Ask questions about a PDF, locally.")
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(
        name: str,
        run: Callable[[argparse.Namespace], None],
        help_text: str,
        *parents: argparse.ArgumentParser,
    ) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text, parents=[common, *parents])
        command.set_defaults(run=run)
        return command

    add("index", run_index, "read and index a PDF")
    search_command = add("search", run_search, "show matching chunks, without a chat model", search)
    search_command.add_argument("question", type=non_blank)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
        print(end="", flush=True)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:  # the reader closed early, as in: ragingbook search ... | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (ModelError, PdfError, OSError, ValueError) as error:
        log(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())