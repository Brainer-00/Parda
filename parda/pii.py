"""Recognize supported structured identifiers in OCR lines."""
import re

# Allow common separators, not arbitrary punctuation or unsupported formats.
PATTERNS = {
    "cnic": re.compile(r"(?<!\d)\d{5}[\s-]*\d{7}[\s-]*\d(?!\d)"),
    "phone": re.compile(r"(?<![\w\d])(?:\+?92[\s-]*3|03)\d{2}[\s-]*\d{7}(?!\d)"),
    "email": re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
}


def classify_line(text: str) -> set[str]:
    """Return category labels only; never retain recognized values."""
    return {category for category, pattern in PATTERNS.items() if pattern.search(text)}
