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


def print_piece(piece: str) -> None:
    print(piece, end="", flush=True)


def get_chunks(retriever: Retriever, question: str, args: argparse.Namespace) -> list[Chunk]:
    return [chunk for chunk, _ in retriever.search(question, args.k, args.mode)]


def show_answer(retriever: Retriever, question: str, args: argparse.Namespace) -> None:
    chunks = get_chunks(retriever, question, args)
    answer = answer_question(question, chunks, args.llm, on_text=print_piece)
    print(flush=True)  # end the answer before any warning on stderr
    if len(answer.sources) < len(chunks):
        log(f"Note: only the best {len(answer.sources)} of {len(chunks)} chunks fit in the prompt.")
    if answer.unsupported_pages:
        log(f"Warning: cites pages the model was not given: {answer.unsupported_pages}")
    if not answer.refused and not answer.cited_pages:
        log("Warning: this answer cites no page. Check it against the document.")
    if not answer.complete:
        log(f"Warning: the answer reached its limit of {MAX_TOKENS} tokens and may be cut off.")
    if args.show_sources:
        print("\nSources given to the model:")
        for number, chunk in enumerate(answer.sources, start=1):
            print(f"  {number}. {describe_pages(chunk)}: {chunk.text[:100]}...")


def run_ask(args: argparse.Namespace) -> None:
    show_answer(get_retriever(args), args.question, args)


def run_chat(args: argparse.Namespace) -> None:
    retriever = get_retriever(args)
    log("Ask a question, or type 'exit' to leave. Each question is answered on its own.")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            return
        if question.lower() in ("exit", "quit"):
            return
        if not question:
            continue
        try:
            show_answer(retriever, question, args)
        except ModelError as error:
            log(f"Error: {error}")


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

    chat = argparse.ArgumentParser(add_help=False)
    chat.add_argument("--llm", default=LLM, help="path to the TinyLlama GGUF file")

    sources = argparse.ArgumentParser(add_help=False)
    sources.add_argument("--show-sources", action="store_true")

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

    ask_command = add("ask", run_ask, "answer one question", search, chat, sources)
    ask_command.add_argument("question", type=non_blank)
    add("chat", run_chat, "answer questions until you exit", search, chat, sources)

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