"""Vector redrawing of hand-drawn figures (WP5).

A figure crop is classified from its strokes:

* ``bitfield`` – one or more hand-drawn rectangles split into cells by vertical strokes,
  with writing inside (Lecture 26 page-table entries).  Rectangles become regular boxes:
  sides snapped to 0°/90°, boxes on one row share their height, cell text from OCR.
* ``axes_plot`` – two or more long straight lines from a common origin (coordinate axes),
  coloured straight vectors from the origin and a closed curve (Circulation).  Axes and
  vectors become straight arrows with their OCR labels; the curve becomes a smooth closed
  spline (Fourier-smoothed outline, 24 points).
* anything else stays a raster crop.

The scene is drawn back onto a canvas and compared with the source ink (a chamfer check);
a scene that does not explain the strokes falls back to the crop.  One scene feeds the
TikZ (``export/scene_export.py``), SVG and PNG exports.
"""
from __future__ import annotations

import math
from pathlib import Path

import re

import cv2
import numpy as np

from recognition.arrow_strokes import end_spread, endpoints, thin


def page_lines(ink):
    """Printed ruling: straight lines at least a third of the page long."""
    height, width = ink.shape
    mask = np.uint8(ink)
    found = np.zeros_like(mask)
    for size, kernel in ((width // 3, (3, 1)), (height // 3, (1, 3))):
        thick = cv2.dilate(mask, np.ones(kernel, np.uint8))
        shape = (1, size) if kernel == (3, 1) else (size, 1)
        found |= cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
    return found.astype(bool) & ink


def words_in(box, ocr_lines):
    """OCR words (box relative to the figure) whose centre lies in ``box``."""
    x1, y1, x2, y2 = box
    found = []
    for line in ocr_lines:
        for word in line.get('words') or [line]:
            bx = word['bbox']
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            if x1 <= cx <= x2 and y1 <= cy <= y2 and word['text'].strip():
                found.append({'text': word['text'].strip(), 'bbox': [bx[0] - x1, bx[1] - y1, bx[2] - x1, bx[3] - y1]})
    return found


def one_edit(a, b):
    """True when ``a`` and ``b`` differ by exactly one substitution, insertion or deletion."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def correct_words(words, vocabulary):
    """Fix single-character OCR misreads in figure labels against the page's transcription.

    Text inside a figure is read by OCR only; the rest of the page was read by the vision
    model, whose words are more reliable.  A label of five or more letters that is not one of
    those words but is one edit away from exactly one of them takes it, keeping its case.
    """
    known = {word.lower() for word in vocabulary if len(word) >= 5}
    fixed = []
    for word in words:
        text = word['text']
        match = re.fullmatch(r'([^A-Za-z]*)([A-Za-z]{5,})([^A-Za-z]*)', text)
        if match and match.group(2).lower() not in known:
            core = match.group(2)
            candidates = [k for k in known if one_edit(core.lower(), k)]
            if len(candidates) == 1:
                new = candidates[0]
                if core.isupper():
                    new = new.upper()
                elif core[0].isupper():
                    new = new[0].upper() + new[1:]
                word = {**word, 'text': match.group(1) + new + match.group(3), 'ocr_text': text}
        fixed.append(word)
    return fixed


# ----------------------------------------------------------------------------- bitfield
def rectangles(ink, line_height):
    """Hand-drawn rectangles: a long top and bottom stroke joined by strokes at both ends.

    Built from straight strokes rather than connected components, because boxes on a figure
    often touch each other, their writing or an arrow.
    """
    height, width = ink.shape
    mask = cv2.dilate(np.uint8(ink), np.ones((3, 3), np.uint8))
    length = int(max(20, 1.5 * line_height))
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    horizontal = cv2.dilate(horizontal, np.ones((5, 9), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(horizontal, connectivity=8)
    strokes = []
    for index in range(1, count):
        x, y, w, h, _ = stats[index]
        if h <= .6 * line_height:
            strokes.append((int(x), int(x + w), y + h / 2))
    strokes.sort(key=lambda s: s[2])
    found = []
    used = set()
    for i, (ax1, ax2, ay) in enumerate(strokes):
        if i in used:
            continue
        for j in range(i + 1, len(strokes)):
            bx1, bx2, by = strokes[j]
            gap = by - ay
            if gap < .45 * line_height:
                continue
            if gap > 3 * line_height:
                break
            overlap = min(ax2, bx2) - max(ax1, bx1)
            if overlap < .7 * min(ax2 - ax1, bx2 - bx1) or j in used:
                continue
            y1, y2 = int(round(ay)), int(round(by))
            inner = mask[y1 + 2:max(y1 + 3, y2 - 1), :].astype(bool)
            reach = max(5, int(.5 * line_height))

            def side(x, outward):
                """Outermost column near x crossed by a vertical stroke, and its coverage."""
                lo, hi = max(0, x - reach), min(width, x + reach + 1)
                cover = inner[:, lo:hi].mean(axis=0) if hi > lo else np.zeros(1)
                strong = np.flatnonzero(cover >= .6)
                if not len(strong):
                    return x, float(cover.max())
                column = strong[-1] if outward > 0 else strong[0]
                return lo + int(column), float(cover[column])

            (x1, left), (x2, right) = side((ax1 + bx1) // 2 + 4, -1), side((ax2 + bx2) // 2 - 4, 1)
            if left >= .6 and right >= .6 and x2 - x1 >= 1.2 * line_height:
                found.append({'bbox': [x1, y1, x2, y2], 'ink': ink[y1:y2 + 1, x1:x2 + 1]})
                used.update((i, j))
                break
    return found


def dividers(rectangle, line_height):
    """x positions (figure coordinates) of vertical strokes splitting a rectangle into cells:
    a stroke must cross the interior and meet both the top and the bottom side (digits don't)."""
    x1, y1, x2, y2 = rectangle['bbox']
    box = cv2.dilate(np.uint8(rectangle['ink']), np.ones((3, 3), np.uint8)).astype(bool)
    h, w = box.shape
    band = max(3, int(round(.2 * h)))
    inner = box[band:h - band]
    if not inner.size:
        return []
    # A divider is a straight stroke from the top side to the bottom side: the longest
    # unbroken vertical run in a 3-column band covers most of the box height.
    wide = box.copy()
    wide[:, 1:] |= box[:, :-1]
    wide[:, :-1] |= box[:, 1:]
    longest = np.zeros(w, int)
    run = np.zeros(w, int)
    for row in wide:
        run = np.where(row, run + 1, 0)
        longest = np.maximum(longest, run)
    columns = np.flatnonzero(longest >= .75 * h)
    groups = []
    for column in columns:
        if column < .1 * w or column > .9 * w:
            continue
        if groups and column - groups[-1][-1] <= 4:
            groups[-1].append(column)
        else:
            groups.append([column])
    found = []
    for group in groups:
        centre = int(round(np.mean(group)))
        # Straight: the stroke's x position along the run follows a line (a digit's bowl doesn't).
        lo, hi = max(0, centre - 4), min(w, centre + 5)
        rows = [(r, np.flatnonzero(box[r, lo:hi]).mean()) for r in range(band, h - band) if box[r, lo:hi].any()]
        if len(rows) >= 3:
            r, x = np.array(rows).T
            residual = x - np.polyval(np.polyfit(r, x, 1), r)
            if residual.std() > 1.0:
                continue
        # Bare: inside the box nothing grows sideways out of the stroke (a 6's bowl, a #'s bars).
        branching = 0
        for r in range(band, h - band):
            left = right = centre
            while left > 0 and box[r, left - 1]:
                left -= 1
            while right < w - 1 and box[r, right + 1]:
                right += 1
            branching += right - left > 9
        if branching > .15 * (h - 2 * band):
            continue
        found.append(centre)
    # Cells narrower than half a line are a letter stroke, not a field.
    edges = [0] + found + [w]
    keep = [c for i, c in enumerate(found, 1) if min(c - edges[i - 1], edges[i + 1] - c) >= .5 * line_height]
    return [x1 + c for c in keep]


def bitfield_scene(ink, ocr_words, line_height):
    boxes = rectangles(ink, line_height)
    if not boxes:
        return None
    # Boxes whose vertical extents overlap form a row: one top, one height.
    boxes.sort(key=lambda b: (b['bbox'][1], b['bbox'][0]))
    rows = []
    for box in boxes:
        if rows and min(rows[-1][-1]['bbox'][3], box['bbox'][3]) - max(rows[-1][-1]['bbox'][1], box['bbox'][1]) > .5 * (box['bbox'][3] - box['bbox'][1]):
            rows[-1].append(box)
        else:
            rows.append([box])
    elements = []
    used = set()
    for row in rows:
        top = int(np.median([b['bbox'][1] for b in row]))
        bottom = int(np.median([b['bbox'][3] for b in row]))
        for box in row:
            x1, _, x2, _ = box['bbox']
            edges = [x1] + dividers(box, line_height) + [x2]
            texts = [[] for _ in edges[1:]]
            for index, word in enumerate(ocr_words):
                b = word['bbox']
                if not (top <= (b[1] + b[3]) / 2 <= bottom and x1 - 4 <= (b[0] + b[2]) / 2 <= x2 + 4):
                    continue
                used.add(index)
                # A word read across a divider ("VF#Page") is cut where the divider crosses it,
                # in proportion to its width.
                text, start, span = word['text'], b[0], max(1, b[2] - b[0])
                def snap(cut):
                    # Prefer a cut at a word boundary or before a capital ("VF#|Page").
                    for shift in (0, -1, 1, -2, 2):
                        at = cut + shift
                        if 0 < at < len(text) and (text[at].isupper() or not text[at - 1].isalnum() or not text[at].isalnum()):
                            return at
                    return cut

                shares = [max(0, min(right, b[2]) - max(left, b[0])) / span for left, right in zip(edges, edges[1:])]
                if max(shares) >= .7:
                    # Mostly inside one cell: the box edge only grazes it.
                    texts[int(np.argmax(shares))].append(text)
                    continue
                for cell, (left, right) in enumerate(zip(edges, edges[1:])):
                    a = snap(min(len(text), max(0, round(len(text) * (left - start) / span)))) if cell else 0
                    z = snap(min(len(text), max(0, round(len(text) * (right - start) / span)))) if cell < len(texts) - 1 else len(text)
                    if text[a:z].strip():
                        texts[cell].append(text[a:z].strip())
            cells = [{'x1': left, 'x2': right, 'text': ' '.join(parts)}
                     for (left, right), parts in zip(zip(edges, edges[1:]), texts)]
            elements.append({'type': 'cells', 'bbox': [x1, top, x2, bottom], 'cells': cells})
    for index, word in enumerate(ocr_words):
        if index not in used:
            b = word['bbox']
            elements.append({'type': 'text', 'at': [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], 'text': word['text']})
    # Remaining strokes between boxes (a ⇓ arrow): drawn as a downward arrow along their axis.
    # Remaining strokes spanning the gap between two rows of boxes (a ⇓ arrow, which OCR
    # often reads as "V"): drawn as a downward arrow; words inside it are dropped.
    cells = [e['bbox'] for e in elements if e['type'] == 'cells']
    covered = np.zeros(ink.shape, bool)
    for x1, y1, x2, y2 in cells:
        covered[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink & ~covered), connectivity=8)
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        cx = x + w / 2
        above = [c for c in cells if c[3] <= y + 6 and c[0] < cx < c[2]]
        below = [c for c in cells if c[1] >= y + h - 6 and c[0] < cx < c[2]]
        if not (above and below) or h < 1.2 * w:
            continue
        gap = min(c[1] for c in below) - max(c[3] for c in above)
        if h < .7 * gap:
            continue
        elements.append({'type': 'arrow', 'from': [float(cx), float(y)], 'to': [float(cx), float(y + h)],
                         'double': bool(w > .25 * line_height)})
        elements = [e for e in elements if not (e['type'] == 'text' and x - 2 <= e['at'][0] <= x + w + 2 and y - 2 <= e['at'][1] <= y + h + 2)]
    return {'type': 'bitfield', 'elements': elements}


# ----------------------------------------------------------------------------- axes plot
def straight_segments(mask, minimum):
    skeleton = np.uint8(thin(mask)) * 255
    lines = cv2.HoughLinesP(skeleton, 1, np.pi / 180, threshold=max(15, int(minimum * .5)),
                            minLineLength=int(minimum), maxLineGap=int(max(4, minimum * .08)))
    return [] if lines is None else [list(map(float, l[0])) for l in lines]


def merge_segments(segments, tolerance):
    """Join collinear Hough pieces into one segment each."""
    merged = []
    for x1, y1, x2, y2 in sorted(segments, key=lambda s: -math.hypot(s[2] - s[0], s[3] - s[1])):
        angle = math.atan2(y2 - y1, x2 - x1) % math.pi
        for other in merged:
            a = other['angle']
            difference = min(abs(angle - a), math.pi - abs(angle - a))
            if difference > math.radians(6):
                continue
            # Distance of this segment's midpoint from the other line.
            ox1, oy1, ox2, oy2 = other['points']
            length = math.hypot(ox2 - ox1, oy2 - oy1)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            distance = abs((ox2 - ox1) * (oy1 - my) - (ox1 - mx) * (oy2 - oy1)) / max(1e-6, length)
            if distance <= tolerance:
                points = np.array([[ox1, oy1], [ox2, oy2], [x1, y1], [x2, y2]])
                direction = np.array([math.cos(a), math.sin(a)])
                along = points @ direction
                other['points'] = [*points[along.argmin()], *points[along.argmax()]]
                break
        else:
            merged.append({'points': [x1, y1, x2, y2], 'angle': angle})
    return [m['points'] for m in merged]


def smooth_closed(points, harmonics=6, samples=24):
    """Closed outline -> smooth control points (low Fourier harmonics remove the hand shake)."""
    points = np.asarray(points, float)
    steps = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([points, points[:1]]), axis=0).T))]
    even = np.linspace(0, steps[-1], 256, endpoint=False)
    closed = np.vstack([points, points[:1]])
    xs, ys = np.interp(even, steps, closed[:, 0]), np.interp(even, steps, closed[:, 1])
    spectrum = np.fft.fft(xs + 1j * ys)
    keep = np.zeros_like(spectrum)
    keep[:harmonics + 1] = spectrum[:harmonics + 1]
    keep[-harmonics:] = spectrum[-harmonics:]
    curve = np.fft.ifft(keep)
    index = np.linspace(0, len(curve), samples, endpoint=False).astype(int)
    return [[round(float(curve[i].real), 1), round(float(curve[i].imag), 1)] for i in index]


def ink_patches(mask, line_height, minimum=12):
    """Groups of leftover strokes (hand-written labels), as bounding boxes."""
    if not mask.any():
        return []
    gap = max(3, int(.3 * line_height))
    joined = cv2.dilate(np.uint8(mask), np.ones((gap, gap), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    found = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        inside = mask[y:y + h, x:x + w]
        if inside.sum() >= minimum:
            ys, xs = np.nonzero(inside)
            found.append([int(x + xs.min()), int(y + ys.min()), int(x + xs.max() + 1), int(y + ys.max() + 1)])
    return found


def axes_scene(ink, labels, colors, ocr_words, line_height):
    """Coordinate axes from a common origin, straight vectors, one smooth curve; whatever
    hand-written labels remain are kept as ink patches (OCR reads arrowheads as letters)."""
    height, width = ink.shape
    size = min(width, height)
    # Short Hough pieces of a slightly wavy stroke are joined first, then judged by length.
    segments = merge_segments(straight_segments(ink, .6 * line_height), max(4, .03 * size))
    segments = [s for s in segments if math.hypot(s[2] - s[0], s[3] - s[1]) >= max(1.2 * line_height, .15 * size)]
    lengths = [math.hypot(s[2] - s[0], s[3] - s[1]) for s in segments]
    long = [s for s, length in zip(segments, lengths) if length >= .3 * size]
    if len(long) < 2:
        return None
    # The origin: the long-segment end shared by the most long segments.
    ends = np.array([p for s in long for p in (s[:2], s[2:])])
    radius = .08 * size
    support = [(np.hypot(*(ends - e).T) <= radius).sum() for e in ends]
    origin = ends[int(np.argmax(support))]
    if max(support) < 2:
        return None
    stroke = max(2, int(round(ink.sum() / max(1, thin(ink).sum()))))
    points = np.argwhere(ink)[:, ::-1].astype(float)
    elements = []
    loose = [np.array(p) for s in segments for p in (s[:2], s[2:])]
    for s in segments:
        a, b = np.array(s[:2]), np.array(s[2:])
        axis = (b - a) / max(1e-6, np.hypot(*(b - a)))
        is_axis = min(np.hypot(*(a - origin)), np.hypot(*(b - origin))) <= radius and math.hypot(*(b - a)) >= .3 * size
        if is_axis:
            tail, head = (a, b) if np.hypot(*(a - origin)) <= np.hypot(*(b - origin)) else (b, a)
            tail = origin
        else:
            # Vectors drawn from one point (n, k, T at a point of C) share their tail;
            # otherwise the head is the end with the wider spread of ink (the chevron).
            def shared(end):
                return sum(np.hypot(*(other - end)) <= .5 * line_height for other in loose) - 1

            if shared(a) != shared(b):
                tail, head = (a, b) if shared(a) > shared(b) else (b, a)
            else:
                spread_a = end_spread(points, a, axis, .5 * line_height)
                spread_b = end_spread(points, b, axis, .5 * line_height)
                tail, head = (a, b) if spread_b >= spread_a else (b, a)
        head = extend(ink, tail, head, 3)
        line = np.zeros(ink.shape, np.uint8)
        cv2.line(line, tuple(int(v) for v in tail), tuple(int(v) for v in head), 1, max(3, 2 * stroke))
        on = labels[line.astype(bool) & ink]
        on = on[on >= 0]
        element = {'type': 'arrow', 'from': [round(float(v), 1) for v in tail], 'to': [round(float(v), 1) for v in head],
                   'axis': bool(is_axis)}
        if len(on):
            pen = int(np.bincount(on).argmax())
            if pen > 0 and pen <= len(colors):
                element['color'] = colors[pen - 1]
        elements.append(element)
    # Strokes not on a straight line (or its arrowhead): the curve and the labels.
    shafts = np.zeros(ink.shape, np.uint8)
    for element in elements:
        f, t = (tuple(int(v) for v in element[k]) for k in ('from', 'to'))
        cv2.line(shafts, f, t, 1, max(5, int(.2 * line_height)))
    # Arrowheads: ink near a tip that touches the shaft (a label beside the tip doesn't).
    heads = np.zeros(ink.shape, np.uint8)
    for element in elements:
        cv2.circle(heads, tuple(int(v) for v in element["to"]), int(.4 * line_height), 1, -1)
    near = ink & heads.astype(bool)
    count, parts, _, _ = cv2.connectedComponentsWithStats(np.uint8(near | shafts.astype(bool)), connectivity=8)
    touching = set(np.unique(parts[shafts.astype(bool)])) - {0}
    covered = shafts.astype(bool) | (near & np.isin(parts, list(touching)))
    rest = ink & ~covered
    count, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(rest), connectivity=8)
    if count > 1:
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[index]
        if min(w, h) >= 1.2 * line_height:
            mask = np.uint8(components == index)
            # Bridge the gaps left where the vectors' tails were cut out of the curve: join
            # stroke ends lying close together.
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            tips = endpoints(thin(mask.astype(bool)))
            for i in range(len(tips)):
                for j in range(i + 1, len(tips)):
                    if np.hypot(*(tips[i] - tips[j])) <= .8 * line_height:
                        cv2.line(mask, tuple(int(v) for v in tips[i]), tuple(int(v) for v in tips[j]), 1, max(3, stroke))
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            # A closed curve leaves a hole: its outline is the hole's contour widened by the stroke.
            holes = [c for c, hr in zip(contours, hierarchy[0]) if hr[3] >= 0]
            if holes:
                hole = max(holes, key=cv2.contourArea)
                if cv2.contourArea(hole) >= .25 * w * h:
                    outer = max((c for c, hr in zip(contours, hierarchy[0]) if hr[3] < 0), key=cv2.contourArea)[:, 0, :]
                    inner = hole[:, 0, :]
                    # Middle of the stroke: average the outer and inner outlines, sampled evenly.
                    middle = (np.array(smooth_closed(outer, 8, 96)) + _nearest(np.array(smooth_closed(outer, 8, 96)), inner)) / 2
                    curve = {'type': 'closed_curve', 'points': smooth_closed(middle, 6, 24)}
                    elements.append(curve)
                    drawn = np.zeros(ink.shape, np.uint8)
                    cv2.polylines(drawn, [np.int32(curve['points'])], True, 1, int(.45 * line_height))
                    rest &= ~drawn.astype(bool)
    join_tails(elements, line_height)
    drawn = draw_scene({'elements': elements}, ink.shape, 1)
    to_drawn = cv2.distanceTransform(np.uint8(~drawn) * 255, cv2.DIST_L2, 3)
    for box in ink_patches(rest, line_height):
        x1, y1, x2, y2 = box
        # A sliver of a wobbly stroke beside its redrawn line is not a label.
        if (to_drawn[y1:y2, x1:x2][rest[y1:y2, x1:x2]] <= .2 * line_height).mean() >= .8:
            continue
        on = labels[y1:y2, x1:x2][rest[y1:y2, x1:x2]]
        on = on[on >= 0]
        element = {'type': 'patch', 'bbox': box}
        if len(on):
            pen = int(np.bincount(on).argmax())
            if 0 < pen <= len(colors):
                element['color'] = colors[pen - 1]
        elements.append(element)
    return {'type': 'axes_plot', 'elements': elements}


def join_tails(elements, line_height):
    """Vectors drawn from one point (n, k and T at a point of C) start at exactly one point,
    and that point lies on the curve when the curve passes next to it."""
    vectors = [e for e in elements if e['type'] == 'arrow' and not e['axis']]
    curve = next((e for e in elements if e['type'] == 'closed_curve'), None)
    dense = None
    if curve:
        ring = np.array(curve['points'] + curve['points'][:1], float)
        dense = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in zip(ring[:-1], ring[1:])])
    groups = []
    for vector in vectors:
        tail = np.array(vector['from'])
        group = next((g for g in groups if min(np.hypot(*(tail - np.array(o['from']))) for o in g) <= .9 * line_height), None)
        if group is None:
            groups.append([vector])
        else:
            group.append(vector)
    for group in groups:
        point = np.mean([v['from'] for v in group], axis=0)
        if dense is not None:
            distances = np.hypot(*(dense - point).T)
            if distances.min() <= .9 * line_height:
                point = dense[int(np.argmin(distances))]
        if len(group) < 2 and (dense is None or np.hypot(*(np.array(group[0]['from']) - point)) == 0):
            continue
        for vector in group:
            vector['from'] = [round(float(v), 1) for v in point]


def extend(ink, tail, head, gap):
    """Move ``head`` outward along the shaft while the stroke continues (Hough stops early
    where a hand-drawn line bends a little)."""
    height, width = ink.shape
    direction = (head - tail) / max(1e-6, np.hypot(*(head - tail)))
    normal = np.array([-direction[1], direction[0]])
    last, step = head, 0
    while step - np.hypot(*(last - head)) <= gap:
        step += 1
        point = head + step * direction
        hit = False
        for offset in (0, -1, 1, -2, 2):
            x, y = (point + offset * normal).round().astype(int)
            if not (0 <= x < width and 0 <= y < height):
                return last
            hit |= bool(ink[y, x])
        if hit:
            last = point
    return last


def _nearest(points, targets):
    """For each point, the nearest target point."""
    distance = np.hypot(points[:, None, 0] - targets[None, :, 0], points[:, None, 1] - targets[None, :, 1])
    return targets[distance.argmin(axis=1)].astype(float)


# ----------------------------------------------------------------------------- self-check
def draw_scene(scene, shape, stroke):
    canvas = np.zeros(shape, np.uint8)
    for element in scene['elements']:
        kind = element['type']
        if kind == 'cells':
            x1, y1, x2, y2 = (int(v) for v in element['bbox'])
            cv2.rectangle(canvas, (x1, y1), (x2, y2), 1, stroke)
            for cell in element['cells'][1:]:
                cv2.line(canvas, (int(cell['x1']), y1), (int(cell['x1']), y2), 1, stroke)
        elif kind == 'arrow':
            cv2.line(canvas, tuple(int(v) for v in element['from']), tuple(int(v) for v in element['to']), 1, stroke)
        elif kind == 'closed_curve':
            cv2.polylines(canvas, [np.int32(element['points'])], True, 1, stroke)
    return canvas.astype(bool)


def chamfer(scene, ink, stroke, strokes=None):
    """Mean distance (px) from drawn strokes to source ink, and the share of the non-text
    ``strokes`` (default: all ink) within reach of a drawn stroke."""
    strokes = ink if strokes is None else strokes
    drawn = draw_scene(scene, ink.shape, stroke)
    if not drawn.any() or not ink.any():
        return float('inf'), 0.0
    to_ink = cv2.distanceTransform(np.uint8(~ink) * 255, cv2.DIST_L2, 3)
    to_drawn = cv2.distanceTransform(np.uint8(~drawn) * 255, cv2.DIST_L2, 3)
    return float(to_ink[drawn].mean()), float((to_drawn[strokes] <= 3 * stroke).mean()) if strokes.any() else 0.0


def vectorize(rgb_crop, ink, labels, colors, ocr_words, line_height):
    """Scene for a figure crop, or None (keep the raster) with the reason."""
    if ink.sum() < 50:
        return None, 'no strokes'
    stroke = max(2, int(round(ink.sum() / max(1, thin(ink).sum()))))
    text_ink = np.zeros(ink.shape, bool)
    for word in ocr_words:
        b = [int(v) for v in word['bbox']]
        text_ink[max(0, b[1]):b[3], max(0, b[0]):b[2]] = True
    for build in (lambda: bitfield_scene(ink, ocr_words, line_height),
                  lambda: axes_scene(ink, labels, colors, ocr_words, line_height)):
        scene = build()
        if not scene:
            continue
        kept = text_ink
        if scene['type'] == 'axes_plot':
            # Labels stay as ink patches; only the redrawn strokes are checked.
            kept = np.zeros(ink.shape, bool)
            for element in scene['elements']:
                if element['type'] == 'patch':
                    x1, y1, x2, y2 = element['bbox']
                    kept[y1:y2, x1:x2] = True
        strokes = ink & ~kept
        distance, explained = chamfer(scene, ink, stroke, strokes)
        patched = float((ink & kept).sum() / max(1, ink.sum())) if scene['type'] == 'axes_plot' else 0.0
        scene['check'] = {'distance': round(distance, 2), 'explained': round(explained, 3),
                          'kept_as_ink': round(patched, 3), 'stroke': stroke}
        # Drawn strokes must lie on source ink and explain most of the non-text strokes, and
        # most of the figure must actually be redrawn.
        if distance <= 2.5 * stroke and explained >= .6 and patched <= .4:
            return scene, 'ok'
        return None, (f"{scene['type']} rejected: distance {distance:.1f}, explained {explained:.2f}, "
                      f"kept as ink {patched:.2f}")
    return None, 'unrecognised drawing'


# ----------------------------------------------------------------------------- pipeline
def line_height_of(ocr_lines, default=40):
    heights = sorted(line['bbox'][3] - line['bbox'][1] for line in ocr_lines)
    return heights[len(heights) // 2] if heights else default


def figure_item(region, source_rgb, palette, ocr_lines, out, ruled=None, line_height=None, vocabulary=()):
    """The page item for a figure region: a redrawn ``diagram`` when its scene passes the
    self-check, else the raster ``figure``.  Writes the scene's PNG, SVG and ink patches
    next to the crop; the diagnosis goes into ``item['vector_check']``."""
    from PIL import Image
    from export.scene_export import scene_png, scene_svg

    figure = {'kind': 'figure', 'path': region['figure'], 'width_fraction': region['width_fraction']}
    x1, y1, x2, y2 = (int(v) for v in region['source_bbox'])
    raw = palette.raw_ink if ruled is None else palette.raw_ink & ~ruled
    ink = raw[y1:y2, x1:x2]
    labels = np.full(ink.shape, -1, np.int16)
    if ink.any():
        labels[ink] = palette.classify_many(palette.a[y1:y2, x1:x2][ink], palette.b[y1:y2, x1:x2][ink]) if palette.points else 0
    words = correct_words(words_in([x1, y1, x2, y2], ocr_lines), vocabulary)
    line_height = line_height or line_height_of(ocr_lines)
    try:
        scene, reason = vectorize(source_rgb[y1:y2, x1:x2], ink, labels, palette.colors, words, line_height)
    except Exception as error:  # a figure never breaks the page: keep the crop
        scene, reason = None, f'error: {error}'
    if not scene:
        figure['vector_check'] = reason
        return figure
    stem = Path(region['figure']).with_suffix('')
    crop = source_rgb[y1:y2, x1:x2]
    for index, element in enumerate(e for e in scene['elements'] if e['type'] == 'patch'):
        px1, py1, px2, py2 = element['bbox']
        alpha = cv2.dilate(np.uint8(ink[py1:py2, px1:px2]) * 255, np.ones((2, 2), np.uint8))
        patch = np.dstack([crop[py1:py2, px1:px2], alpha])
        element['path'] = f'{stem}_ink{index}.png'
        Image.fromarray(patch, 'RGBA').save(out / element['path'])
    size = [x2 - x1, y2 - y1]
    png = f'{stem}_vector.png'
    scene_png(scene, size, out, stroke=scene['check']['stroke']).save(out / png)
    svg = f'{stem}.svg'
    (out / svg).write_text(scene_svg(scene, size, scene['check']['stroke']), encoding='utf-8')
    return {'kind': 'diagram', 'diagram_type': scene['type'], 'scene': scene, 'size': size,
            'path': png, 'svg': svg, 'raster': region['figure'], 'width_fraction': region['width_fraction'],
            'vector_check': reason}
