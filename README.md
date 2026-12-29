# ragingbook

Ask questions about a PDF on your own computer. A small RAG system written from scratch:
no vector database and no RAG framework.

## How it works

1. `pdf.py` reads the PDF page by page.
2. `chunking.py` cuts the pages into chunks of 100 words that remember their pages.
3. `bm25.py` searches by keywords; `vectors.py` and `llm.py` search by meaning with `all-MiniLM-L6-v2`.
4. `retrieve.py` merges both searches (reciprocal rank fusion).
5. `index.py` saves the index, so a PDF is read and embedded only once.
6. `prompt.py` puts the best chunks and the question into a prompt, gets the answer from
   TinyLlama, and checks that the cited pages were really given to the model.
7. `cli.py` is the command line; `evaluate.py` measures search and answers.

## Setup

You need Python 3.13 and [uv](https://docs.astral.sh/uv/). On a Mac, build with GPU support:

```bash
CMAKE_ARGS="-DGGML_METAL=on" uv sync
```

Download the two models (about 90 MB and 750 MB):

```bash
uv run hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
```

```bash
uv run hf download TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf --revision 52e7645ba7c309695bec7ac98f4f005b139cf465 --local-dir models
```

## Use

```bash
uv run ragingbook index book.pdf
uv run ragingbook search book.pdf "your question" --mode hybrid
uv run ragingbook ask book.pdf "your question" --show-sources
uv run ragingbook chat book.pdf
uv run ragingbook eval book.pdf eval/golden.json
```

## Results

Search on *Learning Patterns* (Lydia Hallie and Addy Osmani), 24 answerable questions, top 8 chunks:

| mode | hit rate | MRR | page hits |
|---|---|---|---|
| bm25 | 88% | 0.60 | 88% |
| dense | 58% | 0.48 | 62% |
| hybrid | 88% | 0.61 | 92% |

## Limits

- TinyLlama is a very small model. It often ignores the rule to cite pages, and it can
  answer a question the book does not answer. `ragingbook` warns when an answer cites no
  page or cites a page the model was not given.
- The embedding model is English. Arabic questions about an English book are not found.
- Scanned PDFs without a text layer are not supported.

## Tests

```bash
uv run python -m unittest discover -s tests
```

## Licence

AGPL-3.0-or-later
