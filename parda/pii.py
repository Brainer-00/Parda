"""Recognize supported structured identifiers in OCR lines."""
import re
import unicodedata

# Allow common separators, not arbitrary punctuation or unsupported formats.
PATTERNS = {
    "cnic": re.compile(r"(?<!\d)\d{5}[\s-]*\d{7}[\s-]*\d(?!\d)"),
    "phone": re.compile(r"(?<![\w\d])(?:\+?92[\s-]*3|03)\d{2}[\s-]*\d{7}(?!\d)"),
    "email": re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
}


# A labelled field is sensitive even if OCR corrupts its value.
# Anchor labels to the start of a line to limit false positives.
FIELD_LABELS = {
    "phone": re.compile(r"^\s*(?:phone(?:\s*(?:no\.?|number))?|mobile(?:\s*(?:no\.?|number))?|contact\s*(?:no\.?|number)|tel\.?)\s*[:：]\s*\S", re.I),
    "cnic": re.compile(r"^\s*(?:cnic(?:\s*(?:no\.?|number))?)\s*[:：]\s*\S", re.I),
    "email": re.compile(r"^\s*e[\s-]?mail(?:\s+address)?\s*[:：]\s*\S", re.I),
    "name": re.compile(r"^\s*(?:(?:full|student|father\'?s?|guardian|applicant)\s+name|name)\s*[:：]\s*\S", re.I),
    "student_id": re.compile(r"^\s*(?:student\s+(?:id|number|no\.?)|(?:registration|roll|enrolment|enrollment)\s*(?:id|no\.?|number))\s*[:：]\s*\S", re.I),
    "address": re.compile(r"^\s*(?:(?:residential|home|permanent|postal|mailing|current)\s+address|address)\s*[:：]\s*\S", re.I),
}


def classify_line(text: str) -> set[str]:
    """Return category labels only; never retain recognized values."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-"}))
    categories = {category for category, pattern in PATTERNS.items() if pattern.search(text)}
    categories.update(category for category, pattern in FIELD_LABELS.items() if pattern.search(text))
    return categories

