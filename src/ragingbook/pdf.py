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

