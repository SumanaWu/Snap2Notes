"""Pen marks around the text: separator rules (and, from M3, boxes, underlines, bold).

Pixels decide whether a mark exists and where; the transcription decides what it encloses.
All functions take the rectified RGB page and boxes in its pixel coordinates.
"""
from __future__ import annotations

import cv2
import numpy as np

from recognition.image_geometry import clip_box


def flatten(rgb, sigma=None):
    """Divide out slow illumination (whiteboard glare, shadows); returns float32 RGB in [0, 1]."""
    rgb = rgb.astype(np.float32) + 1
    sigma = sigma or max(15.0, min(rgb.shape[:2]) / 30)
    small = cv2.resize(rgb, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    # A closing removes pen strokes before the blur, so the estimate follows the paper or board.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), sigma / 4)
    background = cv2.resize(background, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(rgb / background, 0, 1)


def ink_mask(rgb, flat=None):
    """Pen strokes (any colour) on light paper or a whiteboard."""
    flat = flatten(rgb) if flat is None else flat
    if not flat.size:
        return np.zeros(flat.shape[:2], bool)
    darkness = 1 - flat.min(axis=2)
    return darkness > .28


def detect_rules(rgb, box, text_boxes, flat=None):
    """Hand-drawn horizontal separator lines inside a text region.

    A rule is one thin stroke spanning at least 45% of the region, starting near the text's
    left margin, with text both above and below it and no text line running through it.
    Notebook ruling (printed across the whole sheet) and highlighter swaths (thick) are
    rejected.  Returns [{'bbox': [x1, y1, x2, y2], 'y': y}] in page coordinates.
    """
    height, width = rgb.shape[:2]
    try:
        x1, y1, x2, y2 = clip_box(box, width, height)
    except ValueError:
        return []
    region_width = x2 - x1
    if region_width < 80 or y2 - y1 < 40:
        return []
    flat = flatten(rgb) if flat is None else flat
    mask = ink_mask(None, flat[y1:y2, x1:x2])
    bridged = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    inside = [b for b in text_boxes if x1 <= (b[0] + b[2]) / 2 <= x2 and y1 <= (b[1] + b[3]) / 2 <= y2]
    heights = sorted(b[3] - b[1] for b in inside) or [30]
    line_height = heights[len(heights) // 2]
    margin = min((b[0] for b in inside), default=x1)
    rules = []
    for label in range(1, count):
        left, top, span, tall, pixels = stats[label]
        if span < .45 * region_width or tall > max(.15 * span, 12):
            continue
        if pixels / span > max(10, .3 * line_height):  # thick: a highlighter, not a pen line
            continue
        if x1 + left - margin > .15 * region_width:
            continue
        ys, xs = np.nonzero(labels[top:top + tall, left:left + span] == label)
        y = y1 + top + float(np.median(ys))
        lo, hi = x1 + left, x1 + left + span
        through = sum(max(0, min(b[2], hi) - max(b[0], lo)) for b in inside
                      if b[1] + .25 * (b[3] - b[1]) < y < b[3] - .25 * (b[3] - b[1]))
        if through > .25 * span:
            continue
        above = any(b[3] <= y + .2 * line_height and b[2] > lo and b[0] < hi for b in inside)
        below = any(b[1] >= y - .2 * line_height and b[2] > lo and b[0] < hi for b in inside)
        if not (above and below):
            continue
        row = ink_mask(None, flat[max(0, int(y) - 4):int(y) + 5])
        if row.any(axis=0).mean() > .75:
            continue
        rules.append({'bbox': [int(lo), int(y1 + top), int(hi), int(y1 + top + tall)], 'y': round(y, 1)})
    return sorted(rules, key=lambda rule: rule['y'])
