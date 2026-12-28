"""Extract clean text from a PDF, one page at a time."""

import re
import sys
import unicodedata
import pymupdf

from dataclasses import dataclass


# PyMuPDF prints warnings about damaged files to stdout, where they would mix with the answer.
pymupdf.set_messages(stream=sys.stderr)


MIN_WORDS_PER_PAGE = 5


class PdfError(ValueError):
    """The PDF cannot be used: unreadable, locked, copying blocked, or without a text layer."""

@dataclass
class Page:
    number: int # 1-based position in the PDF, not the number printed on the page
    text: str


def clean_text(text: str) -> str:
    """Repair line breaks and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    # "server- \nside" becomes "server-side": keep the hyphen, drop the line break.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", text)
    return " ".join(text.split())


def check_access(document: pymupdf.Document, path: str) -> None:
    """Stop if this is not a PDF, it needs a password, or its settings block copying text."""
    if not document.is_pdf:
        raise PdfError(f"Cannot read {path}: it is not a PDF.")
    if document.needs_pass:
        raise PdfError(
            f"{path} could not be opened without a password. "
            "It may need one, or its encryption may be damaged."
        )
    # With no separate owner password, document.permissions allows everything, so read /P too.
    permissions = document.permissions
    if document.xref_get_key(-1, "Encrypt")[0] != "null":
        kind, saved = document.xref_get_key(-1, "Encrypt/P")
        if kind != "int":
            raise PdfError(f"{path} is encrypted, but its copy setting cannot be read.")
        permissions &= int(saved)
    # PDF_PERM_COPY is the copy setting. PDF_PERM_ACCESSIBILITY only covers accessibility tools.
    if not permissions & pymupdf.PDF_PERM_COPY:
        raise PdfError(
            f"{path} does not allow copying text, so ragingbook will not read it. "
            "Ask the publisher for permission or an unrestricted copy."
        )

def extract_pages(path: str) -> list[Page]:
    """Read every page of a PDF. Empty pages are kept so page numbers stay correct."""
    try:
        with pymupdf.open(path, filetype="pdf") as document:
            check_access(document, path)  # before reading any text
            pages = [
                Page(number, clean_text(page.get_text()))
                for number, page in enumerate(document, start=1)
            ]
    except PdfError:
        raise
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase) as error:
        raise PdfError(f"Cannot read {path}: {error}") from error
    words = sum(len(page.text.split()) for page in pages)
    if words < MIN_WORDS_PER_PAGE * max(len(pages), 1):
        raise PdfError(
            f"{path} has almost no text ({words} words on {len(pages)} pages). "
            "It is probably scanned; run OCR on it first."
        )
    return pages
