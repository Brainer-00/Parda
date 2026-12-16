"""Recognize supported identifiers and document-field labels."""
from dataclasses import dataclass
import re
import unicodedata

PATTERNS = {
    "cnic": re.compile(r"(?<!\d)\d{5}[\s-]*\d{7}[\s-]*\d(?!\d)"),
    "phone": re.compile(r"(?<!\w)(?:\+?92[\s-]*3|03)[\s-]*\d[\s-]*\d(?:[\s-]*\d){7}(?!\d)"),
    "email": re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
}

BASE_PHONE = re.compile(r"(?<![\w\d])(?:\+?92[\s-]*3|03)\d{2}[\s-]*\d{7}(?!\d)")

# Keep the original colon-delimited vocabulary as the evaluated ANN baseline.
BASE_LABELS = {
    "phone": r"phone(?:\s*(?:no\.?|number))?|mobile(?:\s*(?:no\.?|number))?|contact\s*(?:no\.?|number)|tel\.?",
    "cnic": r"cnic(?:\s*(?:no\.?|number))?",
    "email": r"e[\s-]?mail(?:\s+address)?",
    "name": r"(?:(?:full|student|father\'?s?|guardian|applicant)\s+name|name)",
    "student_id": r"student\s+(?:id|number|no\.?)|(?:registration|roll|enrolment|enrollment)\s*(?:id|no\.?|number)",
    "address": r"(?:(?:residential|home|permanent|postal|mailing|current)\s+address|address)",
}
FIELD_LABELS = {category: re.compile(rf"^\s*(?:{pattern})\s*[:：]\s*\S", re.I)
                for category, pattern in BASE_LABELS.items()}

# These expressions describe the label, not the sensitive value. Use anchored
# matches and require a separator, whitespace or end of line.
ALIASES = {
    "name": r"(?:father(?:['’]?s)?|mother(?:['’]?s)?|parent|guardian|holder|cardholder)\s+name|[fm]\s*/\s*name",
    "student_id": r"(?:reg(?:istration)?\.?|roll|enrol(?:l)?ment|student)\s*(?:id|no\.?|number|#)|reg\.?",
    "cnic": r"(?:national\s+)?identity\s+(?:number|no\.?|#)|cnic\s*#",
    "phone": r"(?:res(?:idential|idence)?\.?\s*)?(?:tel(?:ephone)?\.?|phone|mobile|cell|contact)\s*(?:no\.?|number|#)?",
    "address": r"res(?:idential|idence)?\.?\s*address",
    "email": r"e[\s-]?mail\s*(?:id|#)",
}
LABELS = {
    category: re.compile(rf"^\s*(?:{ALIASES[category]}|{pattern})(?=\s|[:：#]|$)(?:\s*[:：#]\s*|\s+|$)", re.I)
    for category, pattern in BASE_LABELS.items()
}
EMERGENCY = re.compile(
    r"^\s*(?:in\s+case\s+of\s+emergency\s*[,.:]?\s*(?:please\s+)?(?:inform|contact|notify)"
    r"|emergency\s+contact(?:\s+(?:name|number|no\.?))?)(?=\s|[:：#]|$)(?:\s*[:：#]\s*|\s+|$)", re.I)
OTHER_FIELD = re.compile(
    r"^\s*(?:class|department|academic\s+year|gender|sex|country\s+of\s+stay|nationality|"
    r"date\s+of\s+(?:birth|issue|expiry|expiration)|dob|blood\s+group|"
    r"(?:holder(?:['’]s)?\s+)?signature|valid(?:ity|\s+until)|issuing\s+authority)"
    r"(?=\s|[:：#]|$)", re.I)


@dataclass(frozen=True)
class FieldLabel:
    categories: frozenset[str]
    boundary: int
    has_value: bool
    baseline: bool


def field_label(text: str) -> FieldLabel | None:
    # Prefer the longest label (e.g. "Phone Number", not merely "Phone").
    candidates = [(m.end(), frozenset({category}), bool(FIELD_LABELS[category].search(text)))
                  for category, pattern in LABELS.items() if (m := pattern.match(text))]
    if match := EMERGENCY.match(text):
        candidates.append((match.end(), frozenset({"name", "phone"}), False))
    if not candidates:
        return None
    boundary, categories, baseline = max(candidates, key=lambda item: item[0])
    return FieldLabel(categories, boundary, bool(text[boundary:].strip()), baseline)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(
        str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-"}))


def structured_categories(text: str) -> set[str]:
    normalized = normalize(text)
    return {category for category, pattern in PATTERNS.items() if pattern.search(normalized)}


def extended_phone(text: str) -> bool:
    normalized = normalize(text)
    return bool(PATTERNS["phone"].search(normalized)) and not BASE_PHONE.search(normalized)


def classify_line(text: str) -> set[str]:
    """Return category labels only; never retain recognized values."""
    categories = structured_categories(text)
    label = field_label(text)
    if label and label.has_value:
        categories.update(label.categories)
    return categories
