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


def paper_view(rgb):
    """A blackboard photographed as if it were paper: lightness inverted, hue kept.

    Chalk is light writing on a dark board.  Every mark detector here assumes dark pen on a
    light page, so a dark board is mapped with L' = 100 - L in Lab (a, b unchanged): white
    chalk becomes black ink, red chalk stays red, yellow chalk a dark yellow, and the board
    a light, slightly tinted page that ``flatten`` evens out.  Light pages are returned as is.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    # Most of a board is bare board: a dark median with a light tail of writing.
    if np.median(lightness) >= 255 * .4 or np.percentile(lightness, 99) < np.median(lightness) + 50:
        return rgb
    lab = lab.copy()
    lab[..., 0] = 255 - lightness
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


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


def detect_boxes(ink, labels, text_boxes, excluded=()):
    """Hand-drawn rectangles around writing (WP4.3).

    ``ink`` is the page ink mask and ``labels`` the palette label per pixel (0 black, k pen
    k, -1 none): colours are separated first, so a red frame touching black writing is still
    a closed outline of its own.  A box is a thin component whose pixels lie along its own
    bounding rectangle, with all four sides drawn, enclosing OCR text.  Returns
    [{'bbox': [x1, y1, x2, y2], 'label': k}].
    """
    heights = sorted(b[3] - b[1] for b in text_boxes) or [30]
    line = heights[len(heights) // 2]
    found = []
    def straight_parts(mask):
        # Only the long straight strokes: a frame touched by the writing inside it (chalk
        # letters drawn up to the line) separates from that writing here.
        loose = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        across = cv2.morphologyEx(loose, cv2.MORPH_OPEN, np.ones((1, max(15, int(.8 * line))), np.uint8))
        down = cv2.morphologyEx(loose, cv2.MORPH_OPEN, np.ones((max(11, int(.45 * line)), 1), np.uint8))
        parts = (across | down) & cv2.dilate(mask, np.ones((3, 3), np.uint8))
        # Board edges and panel frames are page-sized: not a box around writing.
        count, components, stats, _ = cv2.connectedComponentsWithStats(parts, connectivity=8)
        large = [i for i in range(1, count) if stats[i][2] > .5 * mask.shape[1] or stats[i][3] > .5 * mask.shape[0]]
        if large:
            parts[np.isin(components, large)] = 0
        return parts

    def trimmed(part):
        # Strokes leaving a frame (a stem, an arrow) widen its bounding box: keep the rows
        # and columns between its outermost well-covered sides.
        rows = np.flatnonzero(part.mean(axis=1) >= .5)
        if len(rows) < 2:
            return None
        inner = part[rows[0]:rows[-1] + 1]
        cols = np.flatnonzero(inner.mean(axis=0) >= .5)
        if len(cols) < 2:
            return None
        return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1

    candidates = []
    for label in np.unique(labels[labels >= 0]):
        mask = np.uint8((labels == label) & ink)
        gap = max(3, int(round(line / 8)) | 1)
        for straight, view in ((False, mask), (True, straight_parts(mask))):
            view = cv2.morphologyEx(view, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
            candidates.append((label, straight, view))
    for label, straight, mask in candidates:
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for index in range(1, count):
            x, y, w, h, pixels = stats[index]
            part = components[y:y + h, x:x + w] == index
            if straight:
                cut = trimmed(part)
                if cut is None:
                    continue
                top, bottom, left, right = cut
                part = part[top:bottom, left:right]
                x, y, w, h, pixels = x + left, y + top, right - left, bottom - top, int(part.sum())
            if not (.8 * line <= h <= 6 * line and w >= 1.2 * line and w <= 40 * line):
                continue
            band = max(3, int(round(.18 * min(w, h))))
            border = np.zeros_like(part)
            border[:band], border[-band:], border[:, :band], border[:, -band:] = True, True, True, True
            if part[border].sum() < .85 * pixels:
                continue
            sides = [part[:band].any(axis=0).mean(), part[-band:].any(axis=0).mean(),
                     part[:, :band].any(axis=1).mean(), part[:, -band:].any(axis=1).mean()]
            # A side may be hidden under writing of another colour (an integral sign drawn
            # over a red frame): then that side must at least be covered by other ink.
            weak = int(np.argmin(sides))
            if sorted(sides)[1] < .7:
                continue
            if sides[weak] < .6:
                # The strip reaches outward too: a side drawn as a separate stroke just beyond.
                strips = [np.s_[max(0, y - band):y + band, x:x + w], np.s_[y + h - band:y + h + band, x:x + w],
                          np.s_[y:y + h, max(0, x - band):x + band], np.s_[y:y + h, x + w - band:x + w + band]]
                hidden = ink[strips[weak]]
                covered = hidden.any(axis=0).mean() if weak < 2 else hidden.any(axis=1).mean()
                if covered < .6:
                    continue
            # Thin: about one stroke along the perimeter, not a filled blob or a scribble.
            if pixels > 2.2 * (w + h) * max(3, .12 * line) * 1.0 + 4 * band * band:
                continue
            box = [int(x), int(y), int(x + w), int(y + h)]
            if any(min(box[2], e[2]) - max(box[0], e[0]) > 0 and min(box[3], e[3]) - max(box[1], e[1]) > 0
                   and (min(box[2], e[2]) - max(box[0], e[0])) * (min(box[3], e[3]) - max(box[1], e[1])) > .3 * w * h
                   for e in excluded):
                continue
            inner = [b for b in text_boxes if box[0] - .2 * line <= (b[0] + b[2]) / 2 <= box[2] + .2 * line
                     and box[1] <= (b[1] + b[3]) / 2 <= box[3]]
            interior = ink[y + band:y + h - band, x + band:x + w - band]
            if not inner and (not interior.size or interior.mean() < .02):
                continue
            if any(min(box[2], f['bbox'][2]) - max(box[0], f['bbox'][0]) > .8 * w and
                   min(box[3], f['bbox'][3]) - max(box[1], f['bbox'][1]) > .8 * h for f in found):
                continue
            found.append({'bbox': box, 'label': int(label)})
    return found


def underlined(ink, word, others=(), frames=(), excluded=()):
    """True when a thin horizontal stroke runs under a word box (WP4.4).

    The stroke sits just below the word's baseline, covers most of its width and does not
    run on far beyond it (that would be a separator rule or a fraction bar of a formula).
    ``others`` are the other OCR word boxes: a stroke that is part of another word is not
    an underline.
    """
    x1, y1, x2, y2 = (int(round(v)) for v in word)
    height = max(1, y2 - y1)
    width = x2 - x1
    if width < 8:
        return False
    page_height, page_width = ink.shape
    top, bottom = max(0, int(y2 - .35 * height)), min(page_height, int(y2 + .25 * height))
    left, right = max(0, int(x1 - width)), min(page_width, int(x2 + width))
    band = np.uint8(ink[top:bottom, left:right])
    if not band.size:
        return False
    length = max(8, int(.5 * width))
    thick = cv2.dilate(band, np.ones((3, 1), np.uint8))
    stroke = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((1, length), np.uint8)) & band
    count, components, stats, _ = cv2.connectedComponentsWithStats(stroke, connectivity=8)
    for index in range(1, count):
        sx, sy, sw, sh, _ = stats[index]
        lo, hi = left + sx, left + sx + sw
        cover = max(0, min(hi, x2) - max(lo, x1))
        if cover < .6 * width or sw > 1.8 * width + .6 * height or sh > max(6, .3 * height):
            continue
        y = top + sy + sh / 2
        # Ruling continues on both sides of the word; an underline stops near it.
        rows = ink[max(0, int(y) - 4):int(y) + 5]
        beyond = [rows[:, max(0, int(lo - width)):max(0, int(lo - .15 * width))],
                  rows[:, min(page_width, int(hi + .15 * width)):min(page_width, int(hi + width))]]
        if all(side.shape[1] > 4 and side.any(axis=0).mean() > .6 for side in beyond):
            continue
        if rows.any(axis=0).mean() > .35:      # a printed ruling line across the page
            continue
        if any(e[0] <= lo and hi <= e[2] and e[1] <= y <= e[3] for e in excluded):
            continue                           # inside a figure
        # The top or bottom edge of a drawn frame is not an underline.
        if any(f[0] - 4 <= lo and hi <= f[2] + 4 and (abs(y - f[1]) < 8 or abs(y - f[3]) < 8) for f in frames):
            continue
        if any(b[0] < hi and b[2] > lo and b[1] + .2 * (b[3] - b[1]) < y < b[3] - .2 * (b[3] - b[1])
               for b in others):
            continue
        return True
    return False
