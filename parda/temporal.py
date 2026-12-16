"""Experimental short-gap motion propagation for recorded surveillance only."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .redaction import Region


@dataclass
class Track:
    region: Region
    age: int = 0


def overlap(a, b):
    if a.category != b.category:
        return 0.
    w = max(0., min(a.x+a.width, b.x+b.width)-max(a.x, b.x))
    h = max(0., min(a.y+a.height, b.y+b.height)-max(a.y, b.y))
    return w*h / (a.width*a.height+b.width*b.height-w*h)


def trackable(region, shape):
    """Limit propagation of oversized candidates in wide-scene recordings."""
    h, w = shape
    return (region.width * region.height <= max(1024, .01 * h * w)
            and region.width <= .25 * w and region.height <= .25 * h)


def move_region(previous, current, region):
    """Estimate translation by matching a textured local patch, not stale boxes."""
    h, w = previous.shape
    if not trackable(region, previous.shape):
        return None
    x0 = max(0, math.floor(region.x))
    y0 = max(0, math.floor(region.y))
    x1 = min(w, math.ceil(region.x+region.width))
    y1 = min(h, math.ceil(region.y+region.height))
    if x1-x0 < 6 or y1-y0 < 6:
        return None
    patch = previous[y0:y1, x0:x1]
    if float(patch.std()) < 8:
        return None
    radius = min(96, max(12, math.ceil(.6*max(region.width, region.height))))
    sx, sy = max(0, x0-radius), max(0, y0-radius)
    ex, ey = min(w, x1+radius), min(h, y1+radius)
    search = current[sy:ey, sx:ex]
    response = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(response)
    if not math.isfinite(score) or score < .80:
        return None
    # Reject competing distant matches with nearly the same correlation.
    other = response.copy()
    rx, ry = max(2, patch.shape[1]//3), max(2, patch.shape[0]//3)
    other[max(0,my-ry):my+ry+1, max(0,mx-rx):mx+rx+1] = -1
    if float(other.max()) >= score-.035:
        return None
    dx, dy = sx+mx-x0, sy+my-y0
    x = max(0., region.x+dx)
    y = max(0., region.y+dy)
    right = min(float(w), region.x+dx+region.width)
    bottom = min(float(h), region.y+dy+region.height)
    if right <= x or bottom <= y:
        return None
    return Region(region.category, x, y, right-x, bottom-y, region.confidence)


class TemporalMasks:
    """Keep fresh regions; propagate only short, confident missing-region gaps."""
    def __init__(self, max_gap=8):
        if not isinstance(max_gap, int) or not 1 <= max_gap <= 30:
            raise ValueError("Invalid tracking gap")
        self.max_gap = max_gap
        self.previous = None
        self.tracks = []
        self.propagated_regions = 0
        self.propagated_frames = 0

    def update(self, image, regions):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        regions = list(regions)
        for r in regions:
            if (r.category not in {"face", "license_plate"}
                    or not all(math.isfinite(v) for v in (r.x, r.y, r.width, r.height))
                    or r.width <= 0 or r.height <= 0):
                raise ValueError("Invalid temporal region")
        carried = []
        if self.previous is not None and self.previous.shape == gray.shape:
            # Cut detection: large global appearance changes invalidate old tracks.
            a = cv2.resize(self.previous, (64, 36)).astype(np.float32)
            b = cv2.resize(gray, (64, 36)).astype(np.float32)
            if float(np.mean(np.abs(a-b))) < 35:
                for track in self.tracks:
                    if track.age >= self.max_gap:
                        continue
                    moved = move_region(self.previous, gray, track.region)
                    if moved is None:
                        continue
                    if any(overlap(moved, r) >= .3 for r in regions):
                        continue
                    if any(overlap(moved, t.region) >= .5 for t in carried):
                        continue
                    carried.append(Track(moved, track.age+1))
        self.previous = gray
        self.tracks = [Track(r) for r in regions if trackable(r, gray.shape)] + carried
        self.propagated_regions += len(carried)
        self.propagated_frames += bool(carried)
        return regions + [t.region for t in carried]
