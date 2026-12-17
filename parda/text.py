"""Local neural OCR adapter; recognized values remain transient."""
from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np

from .pii import FieldLabel, classify_line, field_label, OTHER_FIELD, extended_phone
from .redaction import Region
from .value_geometry import UnresolvedFieldError, value_start

RETRY_THRESHOLD = 0.95


@dataclass
class OCRDiagnostics:
    line_count: int = 0
    min_confidence: float = 0.0
    min_relative_height: float = 0.0
    retries: int = 0
    unresolved: int = 0
    layout_fields: int = 0


@dataclass
class OCRLine:
    points: np.ndarray
    text: str
    score: float
    chars: object
    categories: set[str]
    label: FieldLabel | None
    extended: bool = False
    recovered: bool = False

    @property
    def bounds(self):
        left, top = self.points.min(axis=0)
        right, bottom = self.points.max(axis=0)
        return left, top, right, bottom


def adjacent_values(label: OCRLine, lines: list[OCRLine]) -> list[int]:
    """Associate nearby OCR boxes, independently of the engine's reading order.

    Prefer a value beside its label, otherwise the nearest aligned box below.
    Other field labels and known non-sensitive headers stop an association.
    Join closely spaced fragments on the same value row, not arbitrary rows.
    """
    lx, ly, lr, lb = label.bounds
    height = lb - ly

    def relation(line):
        x, y, r, b = line.bounds
        h = max(height, b-y)
        overlap = min(lb, b)-max(ly, y)
        if overlap >= .45*min(height, b-y) and x >= lr-.15*h and x-lr <= 8*h:
            return (0, max(0., x-lr))
        aligned = abs(x-lx) <= max(1.7*h, .35*(lr-lx))
        if label.label.categories == {"name", "phone"}:
            aligned = lx-h <= x <= lr+h
        # OCR quadrilaterals often overlap even when the glyph rows do not.
        # Accept modest vertical overlap only if the next box is clearly
        # lower-centered; same-row or stacked labels remain blockers.
        lower = (y+b-ly-lb)/2 >= .45*min(height,b-y)
        if lower and y >= lb-.35*min(height,b-y) and y-lb <= 2.5*h and aligned:
            return (1, max(0., y-lb) + .25*abs(x-lx))
        return None

    ranked = sorted((rank, i) for i, line in enumerate(lines)
                    if line is not label and (rank := relation(line)) is not None)
    if not ranked:
        return []
    # A label or header in the closest slot cannot be skipped to reach a
    # different field's value.
    def blocked(line):
        return line.label is not None or bool(OTHER_FIELD.match(line.text))
    first = None
    for direction in (0, 1):
        candidate = next((i for rank, i in ranked if rank[0] == direction), None)
        if candidate is not None and not blocked(lines[candidate]):
            first = candidate
            break
    if first is None:
        return []
    chosen = [first]
    if not label.label.categories & {"name", "address"}:
        return chosen
    x, y, right, bottom = lines[first].bounds
    h = bottom-y
    fragments = sorted((line.bounds[0], i) for i, line in enumerate(lines)
                       if i != first and line is not label
                       and min(bottom, line.bounds[3])-max(y, line.bounds[1])
                       >= .55*min(h, line.bounds[3]-line.bounds[1])
                       and line.bounds[0] >= right-.1*h)
    for start, i in fragments:
        if start-right > 1.5*h or blocked(lines[i]):
            break
        chosen.append(i)
        right = lines[i].bounds[2]
    return chosen


def regions_from_ocr(result, retry: Callable | None = None, image: np.ndarray | None = None,
                     diagnostics: OCRDiagnostics | None = None, *,
                     allow_unresolved: bool = False,
                     required_categories: frozenset[str] | None = None) -> list[Region]:
    boxes, texts, scores = result.boxes, result.txts, result.scores
    if boxes is None and texts is None and scores is None:
        return []
    if boxes is None or texts is None or scores is None:
        raise ValueError("Incomplete OCR result")
    if not (len(boxes) == len(texts) == len(scores)):
        raise ValueError("Inconsistent OCR result")
    words = getattr(result, "word_results", None)
    if words is None or len(words) != len(texts):
        words = [None] * len(texts)
    lines = []
    for box, text, score, chars in zip(boxes, texts, scores, words):
        points = np.asarray(box, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid OCR coordinates")
        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1 or right <= left or bottom <= top:
            raise ValueError("Invalid OCR confidence or geometry")
        if diagnostics is not None:
            relative_height = (bottom-top)/image.shape[0] if image is not None else 0.
            diagnostics.min_confidence = min(diagnostics.min_confidence, score) if diagnostics.line_count else score
            diagnostics.min_relative_height = min(diagnostics.min_relative_height, relative_height) if diagnostics.line_count else relative_height
            diagnostics.line_count += 1
        line = OCRLine(points, text, score, chars, classify_line(text), field_label(text), extended_phone(text))
        if not line.categories and line.label is None and score < RETRY_THRESHOLD and retry is not None:
            if diagnostics is not None:
                diagnostics.retries += 1
            for candidate, confidence in retry(points):
                matches, label = classify_line(candidate), field_label(candidate)
                if matches or label:
                    line.categories.update(matches)
                    line.label = label or line.label
                    line.extended |= extended_phone(candidate)
                    line.recovered = True
                    line.score = max(line.score, float(confidence))
        lines.append(line)

    # Resolve labels in a second pass, including labels detected after values.
    # Give the closest candidate to a single field; a different label never
    # inherits a value already assigned to another field.
    associations = {}
    for line in sorted(lines, key=lambda item: (item.bounds[1], item.bounds[0])):
        label = line.label
        if not label or label.has_value:
            continue
        candidates = adjacent_values(line, lines)
        if candidates and all(i not in associations for i in candidates):
            for i in candidates:
                associations[i] = label.categories
        else:
            selected = required_categories is None or bool(label.categories & required_categories)
            if selected and not allow_unresolved:
                raise UnresolvedFieldError("Sensitive label without a localized value")
            if selected and diagnostics is not None:
                diagnostics.unresolved += 1

    regions = []
    for i, line in enumerate(lines):
        label = line.label
        if diagnostics is not None and ((label and not label.baseline) or i in associations or line.extended):
            diagnostics.layout_fields += 1
        if label and not label.has_value:
            continue
        categories = line.categories | associations.get(i, frozenset())
        cut = None
        if label and not line.recovered and len(categories) == 1:
            cut = value_start(image, line.points, line.text, line.chars, line.score)
        status = ("preserved" if cut is not None else "fallback") if label else None
        if i in associations:
            status = "preserved"
        left, top, right, bottom = line.bounds
        for category in sorted(categories):
            x = left if cut is None else cut
            regions.append(Region(category, x, top, right-x, bottom-top, line.score, status))
    return regions


def crop_line(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Crop the original text region with a modest margin, clipped to the image."""
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    h, w = image.shape[:2]
    pad = max(2, math.ceil((bottom - top) * 0.12))
    x0, y0 = max(0, math.floor(left) - pad), max(0, math.floor(top) - pad)
    x1, y1 = min(w, math.ceil(right) + pad), min(h, math.ceil(bottom) + pad)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Empty OCR retry crop")
    return image[y0:y1, x0:x1].copy()


class TextDetector:
    def __init__(self, *, allow_unresolved=False, required_categories=None):
        self.allow_unresolved = allow_unresolved
        self.required_categories = required_categories
        from rapidocr import RapidOCR
        self.engine = RapidOCR(params={"Global.log_level": "error"})
        self.last_diagnostics = None

    def detect(self, image: np.ndarray) -> list[Region]:
        self.last_diagnostics = None
        # Set flags on each call: RapidOCR may retain per-call configuration.
        result = self.engine(image, use_det=True, use_cls=True, use_rec=True,
                             return_word_box=True, return_single_char_box=True)

        def retry(points):
            crop = crop_line(image, points)
            # The original box has already been detected. Bypass the direction
            # classifier on this retry in case it incorrectly rotated the line.
            retry_result = self.engine(crop, use_det=False, use_cls=False, use_rec=True,
                                       return_word_box=False, return_single_char_box=False)
            texts, scores = retry_result.txts, retry_result.scores
            if texts is None and scores is None:
                return []
            if texts is None or scores is None or len(texts) != len(scores):
                raise ValueError("Incomplete OCR retry result")
            return list(zip(texts, scores))

        diagnostics = OCRDiagnostics()
        regions = regions_from_ocr(result, retry, image, diagnostics,
                                   allow_unresolved=self.allow_unresolved,
                                   required_categories=self.required_categories)
        self.last_diagnostics = diagnostics
        return regions

    def text_boxes(self, image: np.ndarray) -> list[Region]:
        """Fast camera option: detect and conceal every located text box."""
        result = self.engine(image, use_det=True, use_cls=False, use_rec=False,
                             return_word_box=False, return_single_char_box=False)
        if result.boxes is None and result.scores is None:
            return []
        if result.boxes is None or result.scores is None or len(result.boxes) != len(result.scores):
            raise ValueError("Incomplete text detection")
        regions = []
        for box, score in zip(result.boxes,result.scores):
            points = np.asarray(box,dtype=float)
            if points.shape != (4,2) or not np.isfinite(points).all() or not 0 <= float(score) <= 1:
                raise ValueError("Invalid text detection")
            left,top = points.min(axis=0)
            right,bottom = points.max(axis=0)
            if right <= left or bottom <= top:
                raise ValueError("Invalid text geometry")
            regions.append(Region("text",left,top,right-left,bottom-top,float(score)))
        return regions
