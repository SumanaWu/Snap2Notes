"""Annotation arrows between content items, detected from pixels (WP4.6).

An annotation arrow is a stroke that is not writing: after the OCR word boxes, figures and
detected frames are removed, a long thin connected stroke remains.  Its skeleton gives two
extreme ends; the end with an arrowhead is wider across the shaft (the two arms of the V).
Each end is snapped to the nearest content item.  Ambiguous strokes abstain.
"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np

DEBUG = None
STATE = {'reason': ''}

GLYPHS = ['→', '↘', '↓', '↙', '←', '↖', '↑', '↗']


def direction_glyph(dx, dy):
    """Arrow glyph for an image-space direction (y grows downwards)."""
    angle = math.degrees(math.atan2(dy, dx)) % 360
    return GLYPHS[int((angle + 22.5) // 45) % 8]


def thin(mask):
    mask = np.uint8(mask) * 255
    if hasattr(cv2, 'ximgproc'):
        return cv2.ximgproc.thinning(mask) > 0
    # Morphological skeleton (fallback without opencv-contrib).
    skeleton = np.zeros(mask.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(mask):
        eroded = cv2.erode(mask, element)
        skeleton |= mask & ~cv2.dilate(eroded, element)
        mask = eroded
    return skeleton > 0


def endpoints(skeleton):
    neighbours = cv2.filter2D(np.uint8(skeleton), -1, np.ones((3, 3), np.float32)) - np.uint8(skeleton)
    y, x = np.nonzero(skeleton & (neighbours == 1))
    return np.stack([x, y], axis=1) if len(x) else np.zeros((0, 2), int)


def end_spread(points, end, axis, radius):
    """Perpendicular spread of the stroke near one end, relative to the shaft direction."""
    near = points[np.hypot(*(points - end).T) <= radius]
    if len(near) < 4:
        return 0.0
    normal = np.array([-axis[1], axis[0]])
    offsets = (near - end) @ normal
    return float(np.percentile(offsets, 95) - np.percentile(offsets, 5))


def stroke_arrow(component, line_height):
    """Tail, head, shape of one connected stroke, or None when it is not an arrow."""
    # Padding keeps end pixels off the crop border (reflected borders hide endpoints).
    found = _stroke_arrow(np.pad(component, 3), line_height)
    if STATE.get('shaft'):
        STATE['shaft']['ends'] = [[x - 3, y - 3] for x, y in STATE['shaft']['ends']]
    if found:
        found['tail'] = [found['tail'][0] - 3, found['tail'][1] - 3]
        found['head'] = [found['head'][0] - 3, found['head'][1] - 3]
    return found


def _stroke_arrow(component, line_height):
    STATE['shaft'] = None
    skeleton = thin(component)
    length = int(skeleton.sum())
    ends = endpoints(skeleton)
    STATE['reason'] = f'short skeleton {length} ends {len(ends)}'
    if length < .8 * line_height or len(ends) < 2:
        return None
    distances = np.hypot(*(ends[:, None, :] - ends[None, :, :]).transpose(2, 0, 1))
    i, j = np.unravel_index(distances.argmax(), distances.shape)
    first, second = ends[i].astype(float), ends[j].astype(float)
    span = float(distances[i, j])
    STATE['reason'] = f'short span {span:.0f}'
    if span < .75 * line_height:
        return None
    points = np.stack(np.nonzero(component)[::-1], axis=1).astype(float)
    axis = (second - first) / span
    radius = min(max(.45 * line_height, .22 * span), 1.1 * line_height)
    stroke = max(1.0, component.sum() / max(1, length))
    a, b = end_spread(points, first, axis, radius), end_spread(points, second, axis, radius)
    # The head is a V: much wider across the shaft than the tail, by width and by arm endpoints.
    arms = [int((np.hypot(*(ends - end).T) <= radius).sum()) - 1 for end in (first, second)]
    wide, narrow = (b, a) if b >= a else (a, b)
    head_is_second = b >= a
    STATE['reason'] = f'head wide={wide:.1f} narrow={narrow:.1f} stroke={stroke:.1f} arms={arms}'
    skeleton_points = np.stack(np.nonzero(skeleton)[::-1], axis=1).astype(float)
    def outward(end):
        near = skeleton_points[np.hypot(*(skeleton_points - end).T) <= .8 * line_height]
        vector = end - near.mean(axis=0) if len(near) else end - (first + second) / 2
        return (vector / max(1e-6, np.hypot(*vector))).tolist()
    # A plain shaft: its head may be a separate stroke (``detached_head``).
    chord = (second - first) / span
    offsets = (skeleton_points - first) @ np.array([-chord[1], chord[0]])
    STATE['shaft'] = {'ends': [first.tolist(), second.tolist()], 'outward': [outward(first), outward(second)],
                      'span': span, 'thin': wide < max(3 * stroke, .28 * line_height),
                      'bend': float(np.abs(offsets).max() / span) if len(offsets) else 0.0}
    if wide < max(3 * stroke, .28 * line_height) or wide < 1.7 * max(narrow, stroke):
        return None
    if wide > 1.6 * line_height:
        return None
    # Open V heads leave two arm tips; a closed or filled head is accepted when much wider.
    if arms[1 if head_is_second else 0] < 1 and wide < 2.6 * max(narrow, stroke):
        return None
    STATE['reason'] = 'ok'
    tail, head = (first, second) if head_is_second else (second, first)
    # A straight stroke stays close to its chord; otherwise it is drawn as a curve.
    chord = head - tail
    normal = np.array([-chord[1], chord[0]]) / max(1e-6, np.hypot(*chord))
    bulge = (skeleton_points - tail) @ normal
    deviation = float(bulge[np.argmax(np.abs(bulge))]) if len(bulge) else 0.0
    shape = 'curve' if abs(deviation) > .12 * span else 'straight'
    return {'tail': tail.tolist(), 'head': head.tolist(), 'shape': shape,
            'bend': round(deviation / span, 3), 'length': round(span, 1)}


def box_distance(point, box):
    x, y = point
    dx = max(box[0] - x, 0, x - box[2])
    dy = max(box[1] - y, 0, y - box[3])
    return math.hypot(dx, dy)


def detached_head(shaft, labels, stats, index, offset, line_height):
    """A long plain shaft whose arrowhead (a small chevron) was drawn as a separate stroke."""
    # Separator rules and board edges are straight; a hand-drawn connector with a separate
    # head is a curved stroke.
    if not shaft['thin'] or shaft['span'] < 1.5 * line_height or shaft['bend'] < .03:
        return None
    heads = []
    for number, (end, direction) in enumerate(zip(shaft['ends'], shaft['outward'])):
        end = np.array(end, float) + offset
        direction = np.array(direction)
        normal = np.array([-direction[1], direction[0]])
        reach = int(round(.7 * line_height))
        x1, y1 = max(0, int(end[0]) - reach), max(0, int(end[1]) - reach)
        window = labels[y1:int(end[1]) + reach + 1, x1:int(end[0]) + reach + 1]
        for other in set(np.unique(window)) - {0, index}:
            ox, oy, ow, oh, oarea = stats[other]
            if max(ow, oh) > 1.2 * line_height or max(ow, oh) < .25 * line_height:
                continue
            ys, xs = np.nonzero(labels[oy:oy + oh, ox:ox + ow] == other)
            points = np.stack([xs + ox, ys + oy], axis=1).astype(float) - end
            along, across = points @ direction, points @ normal
            # A chevron sits on the end of the shaft and opens back towards it.
            if np.hypot(*points.T).min() > .45 * line_height or along.mean() < -.15 * line_height:
                continue
            if np.percentile(across, 95) - np.percentile(across, 5) < .25 * line_height:
                continue
            tip = points[np.argmax(along)] + end
            heads.append((number, tip, [int(ox), int(oy), int(ox + ow), int(oy + oh)]))
    if len({number for number, _, _ in heads}) != 1:
        return None
    number, tip, chevron = heads[0]
    tail = np.array(shaft['ends'][1 - number], float) + offset
    span = float(np.hypot(*(tip - tail)))
    return {'tail': (tail - offset).tolist(), 'head': (tip - offset).tolist(), 'shape': 'curve',
            'bend': round(shaft['bend'], 3), 'length': round(span, 1), 'head_box': chevron}


def detect_arrows(palette, words, frames=(), excluded=(), line_height=None):
    """Arrow strokes on a page: list of {'tail','head','shape','bend','color','bbox'}.

    ``words`` are OCR word boxes with their text, ``(bbox, text)``.  A stroke mostly inside
    words is writing; a one- or two-character "word" (OCR often reads ``↓`` as ``V``) does
    not count as writing.
    """
    ink = palette.ink.copy()
    height, width = ink.shape
    heights = sorted(b[3] - b[1] for b, _ in words)
    line_height = line_height or (heights[len(heights) // 2] if heights else 40)
    writing = np.zeros(ink.shape, bool)
    for box, text in words:
        if len(re.sub(r'\W', '', text)) < 3:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        writing[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = True
    pad = max(2, int(round(.08 * line_height)))
    for box in excluded:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        ink[max(0, y1 - pad):min(height, y2 + pad), max(0, x1 - pad):min(width, x2 + pad)] = False
    # A frame's own outline is removed; an arrow may start inside it.
    band = max(3, int(round(.12 * line_height)))
    for frame in frames:
        x1, y1, x2, y2 = (int(round(v)) for v in frame['bbox'])
        outline = np.zeros(ink.shape, bool)
        outline[max(0, y1 - band):min(height, y2 + band), max(0, x1 - band):min(width, x2 + band)] = True
        outline[y1 + band:y2 - band, x1 + band:x2 - band] = False
        ink &= ~outline
    # Arrows connect writing: strokes outside the written area (board frame, magnets) are ignored.
    if words:
        margin = .5 * line_height
        area_box = [min(b[0] for b, _ in words) - margin, min(b[1] for b, _ in words) - margin,
                    max(b[2] for b, _ in words) + margin, max(b[3] for b, _ in words) + margin]
    else:
        area_box = [0, 0, width, height]
    gap = max(1, int(round(.06 * line_height)))
    joined = cv2.morphologyEx(np.uint8(ink), cv2.MORPH_CLOSE, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    arrows = []
    def note(box, area, found, why):
        if DEBUG is not None:
            DEBUG.append({'bbox': box, 'area': int(area), 'found': found, 'why': why})
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        box = [int(x), int(y), int(x + w), int(y + h)]
        if max(w, h) < .75 * line_height or area < .6 * line_height:
            continue
        outside = x < area_box[0] or y < area_box[1] or x + w > area_box[2] or y + h > area_box[3]
        if outside or x == 0 or y == 0 or x + w >= width or y + h >= height or w > .6 * width or h > .6 * height:
            note(box, area, False, 'border or page-sized');continue
        component = labels[y:y + h, x:x + w] == index
        inside = float(writing[y:y + h, x:x + w][component].mean())
        if inside > .5:
            note(box, area, False, f'writing {inside:.2f}');continue
        # Writing that OCR missed is dense; an arrow is a thin stroke through mostly empty space.
        if area > .18 * w * h and min(w, h) > .5 * line_height:
            note(box, area, False, 'dense');continue
        found = stroke_arrow(component, line_height)
        if not found and STATE.get('shaft'):
            found = detached_head(STATE['shaft'], labels, stats, index, (x, y), line_height)
            if found:
                STATE['reason'] = 'detached head'
        note(box, area, bool(found), STATE['reason'])
        if not found:
            continue
        found['tail'] = [found['tail'][0] + x, found['tail'][1] + y]
        found['head'] = [found['head'][0] + x, found['head'][1] + y]
        found['bbox'] = box
        if 'head_box' in found:
            head_box = found.pop('head_box')
            found['bbox'] = [min(box[0], head_box[0]), min(box[1], head_box[1]), max(box[2], head_box[2]), max(box[3], head_box[3])]
        pixels = np.zeros(ink.shape, bool)
        pixels[y:y + h, x:x + w] = component
        pixels &= palette.raw_ink
        if pixels.sum() >= 10:
            a, b = float(np.median(palette.a[pixels])), float(np.median(palette.b[pixels]))
            found['color'] = palette.classify(a, b)
        else:
            found['color'] = '000000'
        arrows.append(found)
    return arrows


def item_bounds(item, items=()):
    """Page box of an item: its source line, or its region when the region holds only it."""
    layout = item.get('layout') or {}
    if layout.get('line_bbox'):
        return layout['line_bbox']
    region = layout.get('region')
    if region and sum((other.get('layout') or {}).get('region') == region for other in items) == 1:
        return layout.get('bbox')
    return None


def compact(text):
    return re.sub(r'\\[A-Za-z]+|[^0-9A-Za-z]', '', text).casefold()


def attach_arrows(items, arrows, line_height, ocr_lines=(), reach=1.5):
    """Snap each arrow end to the nearest item; returns ``annotation_arrow`` items.

    An item is located by its source line box, by its region when the region holds only
    that item, or else through the nearest OCR line whose text the item contains.  When
    both ends land in one paragraph of two segments, the arrow joins those segments and is
    kept inline: ``inline`` names the segment boundary.
    """
    import difflib
    from export.note_ir import plain_text
    kinds = {'paragraph', 'heading', 'math'}
    # A "line" box taller than two lines is a merge of several source lines: not a location.
    candidates = [(index, box) for index, item in enumerate(items) if item.get('kind') in kinds
                  for box in [item_bounds(item, items)]
                  if box and (box[3] - box[1] <= 2 * line_height or not (item.get('layout') or {}).get('line_bbox'))]
    texts = {index: compact(plain_text(item)) for index, item in enumerate(items) if item.get('kind') in kinds}

    def overlap(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    def locate(point, arrow_box):
        best = min(((box_distance(point, box), index, box) for index, box in candidates), default=None)
        if best and best[0] > reach * line_height:
            best = None
        found = through_ocr(point, arrow_box)
        if found and (best is None or found[0] < best[0]):
            return found
        return best

    def through_ocr(point, arrow_box):
        # The OCR line next to the end, and the item that contains its text.
        # (OCR often reads the arrowhead itself as a letter: lines inside the arrow are skipped.)
        lines = [l for l in ocr_lines if overlap(l['bbox'], arrow_box) < .5 * max(1, (l['bbox'][2] - l['bbox'][0]) * (l['bbox'][3] - l['bbox'][1]))]
        nearest = sorted((box_distance(point, l['bbox']), i) for i, l in enumerate(lines))[:4]
        for distance, number in nearest:
            line = lines[number]
            if distance > reach * line_height:
                break
            words = compact(line['text'])
            if not words:
                continue
            centre = ((line['bbox'][0] + line['bbox'][2]) / 2, (line['bbox'][1] + line['bbox'][3]) / 2)
            scores = []
            for index, text in texts.items():
                match = difflib.SequenceMatcher(None, words, text, autojunk=False).find_longest_match(0, len(words), 0, len(text))
                region = (items[index].get('layout') or {}).get('bbox')
                inside = bool(region) and box_distance(centre, region) == 0
                scores.append((match.size / len(words) + (.5 if inside else 0), index))
            score, index = max(scores, default=(0, None))
            if score >= 1.1 or (len(words) >= 2 and score >= .6):
                return distance, index, line['bbox']
        return None

    output = []
    for arrow in arrows:
        ends = [locate(arrow['tail'], arrow['bbox']), locate(arrow['head'], arrow['bbox'])]
        if not all(ends):
            continue
        (_, source, source_box), (_, target, target_box) = ends
        tail, head = arrow['tail'], arrow['head']
        glyph = direction_glyph(head[0] - tail[0], head[1] - tail[1])
        entry = {'kind': 'annotation_arrow', 'from': source, 'to': target,
                 'from_text': plain_text(items[source])[:80], 'to_text': plain_text(items[target])[:80],
                 'glyph': glyph, 'shape': arrow['shape'], 'bend': arrow['bend'], 'style': {'color': arrow['color']},
                 'layout': {'bbox': arrow['bbox'], 'tail': [round(v) for v in tail], 'head': [round(v) for v in head]}}
        if source == target:
            segments = items[source].get('segments') or []
            if len(segments) != 2 or arrow['length'] < 1.2 * line_height:
                continue
            entry['inline'] = 1
        else:
            side = lambda point, box: 'end' if point[0] > (box[0] + box[2]) / 2 else 'start'
            entry.update({'from_side': side(tail, source_box), 'to_side': side(head, target_box)})
            entry['layout'].update({'from_box': [round(v) for v in source_box], 'to_box': [round(v) for v in target_box]})
        output.append(entry)
    return output


def page_arrows(items, palette, ocr_lines, excluded=()):
    """Detect, attach and (for arrows inside one paragraph) inline the page's annotation arrows."""
    words = [(word['bbox'], word['text']) for line in ocr_lines for word in (line.get('words') or [line])]
    heights = sorted(line['bbox'][3] - line['bbox'][1] for line in ocr_lines)
    if not heights:
        return []
    line_height = heights[len(heights) // 2]
    arrows = detect_arrows(palette, words, palette.boxes, excluded, line_height)
    # An arrow crosses empty space between items; a stroke lying on text lines (an under-
    # brace, a fraction bar run) is part of the writing.
    def covered(box):
        x1, y1, x2, y2 = box
        mask = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), bool)
        for line in ocr_lines:
            b = [int(v) for v in line['bbox']]
            mask[max(0, b[1] - y1):max(0, b[3] - y1), max(0, b[0] - x1):max(0, b[2] - x1)] = True
        return mask.mean()
    arrows = [arrow for arrow in arrows if covered(arrow['bbox']) < .8]
    annotations = attach_arrows(items, arrows, line_height, ocr_lines)
    for annotation in annotations:
        if annotation.get('inline'):
            # Kept as a coloured glyph between the two parts of the paragraph it joins.
            segments = items[annotation['from']]['segments']
            glyph = {'text': ' ' + annotation['glyph'] + ' '}
            if annotation['style']['color'] != '000000':
                glyph['style'] = {'color': annotation['style']['color']}
            segments.insert(annotation['inline'], glyph)
    return annotations
