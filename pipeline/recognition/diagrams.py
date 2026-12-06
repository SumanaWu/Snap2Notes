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

import cv2
import numpy as np

from recognition.arrow_strokes import thin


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


# ----------------------------------------------------------------------------- bitfield
def rectangles(ink, line_height):
    """Hand-drawn rectangles: closed outlines whose ink runs along their bounding box."""
    closed = cv2.morphologyEx(np.uint8(ink), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    found = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if w < 1.2 * line_height or h < .45 * line_height or h > 3 * line_height:
            continue
        component = labels[y:y + h, x:x + w] == index
        band = max(3, int(round(.18 * min(w, h))))
        sides = [component[:band].any(axis=0).mean(), component[-band:].any(axis=0).mean(),
                 component[:, :band].any(axis=1).mean(), component[:, -band:].any(axis=1).mean()]
        if min(sides[:2]) < .8 or min(sides[2:]) < .6:
            continue
        found.append({'bbox': [int(x), int(y), int(x + w), int(y + h)], 'component': component})
    return found


def dividers(rectangle, line_height):
    """x positions (figure coordinates) of vertical strokes splitting a rectangle into cells."""
    x1, y1, x2, y2 = rectangle['bbox']
    component = rectangle['component']
    h = y2 - y1
    band = max(3, int(round(.18 * h)))
    inner = component[band:h - band, :]
    if not inner.size:
        return []
    cover = inner.any(axis=0).astype(float)
    # A divider is a stroke across most of the interior height (columns of any ink).
    rows = inner.mean(axis=0)
    columns = np.flatnonzero((cover > 0) & (np.array([inner[:, i].sum() for i in range(inner.shape[1])]) >= .6 * inner.shape[0]))
    found = []
    for column in columns:
        if column < .08 * (x2 - x1) or column > .92 * (x2 - x1):
            continue
        if found and column - found[-1][-1] <= 3:
            found[-1].append(column)
        else:
            found.append([column])
    return [x1 + int(round(np.mean(group))) for group in found]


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
            cells = []
            for left, right in zip(edges, edges[1:]):
                inside = [i for i, w in enumerate(ocr_words)
                          if left <= (w['bbox'][0] + w['bbox'][2]) / 2 <= right and top <= (w['bbox'][1] + w['bbox'][3]) / 2 <= bottom]
                used.update(inside)
                cells.append({'x1': left, 'x2': right, 'text': ' '.join(ocr_words[i]['text'] for i in inside)})
            elements.append({'type': 'cells', 'bbox': [x1, top, x2, bottom], 'cells': cells})
    for index, word in enumerate(ocr_words):
        if index not in used:
            b = word['bbox']
            elements.append({'type': 'text', 'at': [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], 'text': word['text']})
    # Remaining strokes between boxes (a ⇓ arrow): drawn as a downward arrow along their axis.
    covered = np.zeros(ink.shape, bool)
    for element in elements:
        if element['type'] == 'cells':
            x1, y1, x2, y2 = element['bbox']
            covered[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = True
    for word in ocr_words:
        b = [int(v) for v in word['bbox']]
        covered[max(0, b[1]):b[3], max(0, b[0]):b[2]] = True
    rest = ink & ~covered
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(rest), connectivity=8)
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if h >= .6 * line_height and h >= 1.5 * w and area >= .5 * line_height:
            elements.append({'type': 'arrow', 'from': [x + w / 2, y], 'to': [x + w / 2, y + h], 'double': w > .25 * line_height})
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


def axes_scene(ink, labels, colors, ocr_words, line_height):
    height, width = ink.shape
    minimum = .3 * min(width, height)
    black = ink & (labels <= 0)
    segments = merge_segments(straight_segments(black, minimum), max(4, .06 * min(width, height)))
    if len(segments) < 2:
        return None
    # The origin: the point shared by the most segment ends.
    ends = np.array([p for s in segments for p in (s[:2], s[2:])])
    radius = .12 * min(width, height)
    support = [(np.hypot(*(ends - e).T) <= radius).sum() for e in ends]
    origin = ends[int(np.argmax(support))]
    axes = []
    for s in segments:
        a, b = np.array(s[:2]), np.array(s[2:])
        near, far = (a, b) if np.hypot(*(a - origin)) <= np.hypot(*(b - origin)) else (b, a)
        if np.hypot(*(near - origin)) <= radius:
            axes.append((near, far))
    if len(axes) < 2:
        return None
    elements = []
    used = set()

    def label_near(point, colour=None):
        best = None
        for index, word in enumerate(ocr_words):
            if index in used:
                continue
            b = word['bbox']
            distance = math.hypot(max(b[0] - point[0], 0, point[0] - b[2]), max(b[1] - point[1], 0, point[1] - b[3]))
            if distance <= 1.2 * line_height and (best is None or distance < best[0]):
                best = (distance, index)
        if best is None:
            return None
        used.add(best[1])
        return ocr_words[best[1]]

    for near, far in axes:
        word = label_near(far)
        element = {'type': 'arrow', 'from': origin.tolist(), 'to': far.tolist()}
        if word:
            b = word['bbox']
            element['label'] = {'text': word['text'], 'at': [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]}
        elements.append(element)
    # Coloured straight vectors from near the origin.
    for label, colour in enumerate(colors, 1):
        pixels = np.argwhere(ink & (labels == label))
        if len(pixels) < line_height:
            continue
        points = pixels[:, ::-1].astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).ravel()
        along = (points - [x0, y0]) @ np.array([vx, vy])
        a = np.array([x0, y0]) + along.min() * np.array([vx, vy])
        b = np.array([x0, y0]) + along.max() * np.array([vx, vy])
        if np.hypot(*(b - a)) < .8 * line_height:
            continue
        near, far = (a, b) if np.hypot(*(a - origin)) <= np.hypot(*(b - origin)) else (b, a)
        element = {'type': 'arrow', 'from': near.tolist(), 'to': far.tolist(), 'color': colour}
        word = label_near(far)
        if word:
            b2 = word['bbox']
            element['label'] = {'text': word['text'], 'at': [(b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2], 'color': colour}
        elements.append(element)
    # The largest remaining black stroke, when closed, is the curve.
    covered = np.zeros(ink.shape, np.uint8)
    for element in elements:
        cv2.line(covered, tuple(int(v) for v in element['from']), tuple(int(v) for v in element['to']), 1, int(max(5, .25 * line_height)))
    for word in ocr_words:
        b = [int(v) for v in word['bbox']]
        covered[max(0, b[1]):b[3], max(0, b[0]):b[2]] = 1
    rest = black & ~covered.astype(bool)
    count, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(rest), connectivity=8)
    if count > 1:
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = stats[index]
        if min(w, h) >= 1.5 * line_height:
            mask = np.uint8(components == index)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = max(contours, key=cv2.contourArea)[:, 0, :]
            filled = cv2.contourArea(contour.astype(np.float32))
            if filled >= .3 * w * h:
                element = {'type': 'closed_curve', 'points': smooth_closed(contour)}
                word = label_near([x + w, y + h])
                if word:
                    b = word['bbox']
                    element['label'] = {'text': word['text'], 'at': [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]}
                elements.append(element)
    for index, word in enumerate(ocr_words):
        if index not in used:
            b = word['bbox']
            elements.append({'type': 'text', 'at': [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], 'text': word['text']})
    return {'type': 'axes_plot', 'elements': elements}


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


def chamfer(scene, ink, stroke):
    """Mean distance (px) from drawn strokes to source ink, and the share of ink explained."""
    drawn = draw_scene(scene, ink.shape, stroke)
    if not drawn.any() or not ink.any():
        return float('inf'), 0.0
    to_ink = cv2.distanceTransform(np.uint8(~ink) * 255, cv2.DIST_L2, 3)
    to_drawn = cv2.distanceTransform(np.uint8(~drawn) * 255, cv2.DIST_L2, 3)
    return float(to_ink[drawn].mean()), float((to_drawn[ink] <= 3 * stroke).mean())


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
        distance, explained = chamfer(scene, ink & ~text_ink, stroke)
        scene['check'] = {'distance': round(distance, 2), 'explained': round(explained, 3), 'stroke': stroke}
        # Drawn strokes must lie on source ink, and explain most of the non-text strokes.
        if distance <= 2.5 * stroke and explained >= .6:
            return scene, 'ok'
        return None, f"{scene['type']} rejected: distance {distance:.1f}, explained {explained:.2f}"
    return None, 'unrecognised drawing'
