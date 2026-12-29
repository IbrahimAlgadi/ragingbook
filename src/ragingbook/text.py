"""Turn raw text into comparable search terms, English and Arabic"""

import re
import unicodedata

ARABIC_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
ARABIC_LETTERS = str.maketrans("أإآٱىةیکھ", "اااايهيكه") # the last three letters are Persian or Urdu forms

def normalize_text(text: str) -> str:
    """Fold away differences that should not stop two words from matching."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return ARABIC_MARKS.sub("", text).translate(ARABIC_LETTERS)

def tokenize(text: str) -> list[str]:
    """Split text into normalized words. Punctuation is dropped"""
    return re.findall(r"\w+", normalize_text(text))


