"""Measure pen colors on the rectified RGB image, in the same coordinates as OCR."""
import re
from collections import defaultdict
from difflib import SequenceMatcher

import cv2
import numpy as np

from recognition.image_geometry import clip_box
from recognition.annotation_arrows import recover_leading_arrows
from reconstruction.document_layout import aligned_parts, comparable, overlap


class InkRegion:
    def __init__(self, rgb, box):
        height, width = rgb.shape[:2]
        self.box = clip_box(box, width, height)
        x, y, right, bottom = self.box
        self.rgb = rgb[y:bottom, x:right]
        # Estimate paper from a bounded sample. Channel-wise normalization also
        # makes black ink on cream paper or under a color cast appear neutral.
        stride = max(1, int(np.sqrt(self.rgb.size / (3 * 8000))))
        paper = np.maximum(1, np.percentile(self.rgb[::stride, ::stride], 85, axis=(0, 1)))
        normalized = np.clip(self.rgb * (255 / paper).astype(np.float32), 0, 255).astype(np.uint8)
        self.hsv = cv2.cvtColor(normalized, cv2.COLOR_RGB2HSV)
        # Closing fills narrow strokes while retaining broad highlighter swaths.
        # Channel-wise contrast detects both colored ink and black on a highlight.
        radius = max(3, min(12, round(min(self.rgb.shape[:2]) / 80)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius + 1, 2*radius + 1))
        background = cv2.morphologyEx(normalized, cv2.MORPH_CLOSE, kernel)
        contrast = cv2.subtract(background, normalized).max(axis=2)
        self.ink = (normalized.min(axis=2) < 200) & (contrast > 32)

    def faint_on_light_paper(self):
        """Check for an absence of strong pen strokes in a light-paper crop."""
        if np.median(self.rgb) < 175:
            return False
        pixels = self.hsv[self.ink].astype(float)
        if not len(pixels):
            return True
        saturation, value = pixels[:, 1:].T
        darkest_channel = value * (1 - saturation / 255)
        strong = (value < 140) | ((saturation >= 100) & (darkest_channel < 135))
        return np.mean(strong) < .1

    def highlight(self, box):
        left, top, right, bottom = self.box
        x1, y1, x2, y2 = box
        crop = self.rgb[max(top, int(y1))-top:min(bottom, int(np.ceil(y2)))-top,
                        max(left, int(x1))-left:min(right, int(np.ceil(x2)))-left]
        if not crop.size:
            return False
        hue, saturation, value = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
        yellow = (hue >= 20) & (hue <= 39) & (saturation >= 75) & (value >= 180)
        return yellow.mean() > .22

    def leading_color(self, box):
        x1, y1, x2, y2 = clip_box(box, self.box[2], self.box[3])
        left, top, _, _ = self.box
        x1, y1 = max(left, x1), max(top, y1)
        columns = np.flatnonzero(self.ink[y1-top:y2-top, x1-left:x2-left].sum(axis=0) >= 2)
        gaps = np.flatnonzero(np.diff(columns) > max(12, (y2-y1)*.24))
        if len(gaps):
            end = x1 + int(columns[gaps[0]]) + 1
            if end - x1 <= (x2 - x1) * .35:
                return self.color([x1, y1, end, y2])
        return None

    def color(self, box):
        x, y, right, bottom = self.box
        x1, y1 = np.floor(box[:2]).astype(int)
        x2, y2 = np.ceil(box[2:]).astype(int)
        window = np.s_[max(y, y1)-y:max(y, min(bottom, y2))-y,
                       max(x, x1)-x:max(x, min(right, x2))-x]
        ink = self.ink[window]
        hsv = self.hsv[window][ink]
        if len(hsv) < 4:
            return None
        hue, sat, value = hsv.T
        colored = (sat >= 52) & (sat.astype(float) * value >= 24 * 255)
        if colored.sum() <= .12 * len(hsv):
            return '000000'
        # A circular hue window keeps antialiased edges and JPEG variations
        # together, including reds on either side of the hue discontinuity.
        counts = np.bincount(hue[colored], minlength=180)
        peak = np.convolve(np.pad(counts, 9, mode='wrap'), np.ones(19), mode='valid').argmax()
        distance = np.abs(hue.astype(int) - peak)
        pen = colored & (np.minimum(distance, 180 - distance) <= 9)
        if pen.sum() < .82 * len(hsv):
            return None
        pixels = self.rgb[window][ink][pen]
        strength = pixels.max(axis=1) - pixels.min(axis=1)
        core = pixels[strength >= np.percentile(strength, 65)]
        return ''.join(f'{int(v):02X}' for v in np.median(core, axis=0))

    def line_boxes(self, minimum=2):
        # Only use pixel bands if their count agrees with the transcription.
        x, y, _, _ = self.box
        rows = np.flatnonzero(self.ink.sum(axis=1) >= minimum)
        if not len(rows):
            return []
        bands = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1)
        boxes = []
        for band in bands:
            top, bottom = int(band[0]), int(band[-1]) + 1
            columns = np.flatnonzero(self.ink[top:bottom].sum(axis=0) >= 2)
            if len(columns):
                boxes.append([x + int(columns[0]), y + top, x + int(columns[-1]) + 1, y + bottom])
        return boxes

    def separated_colors(self):
        """Return two distinct ink colors separated by whitespace on one row."""
        columns = np.flatnonzero(self.ink.sum(axis=0) >= 2)
        if len(columns) < 2:
            return None
        gaps = np.diff(columns)
        index = gaps.argmax()
        if gaps[index] < self.ink.shape[1] * .04:
            return None
        left, top, right, bottom = self.box
        split = left + int(columns[index] + columns[index + 1]) // 2
        colors = self.color([left, top, split, bottom]), self.color([split, top, right, bottom])
        return colors if all(colors) and colors[0] != colors[1] else None


def annotate_ink(items, rgb, box, ocr_lines):
    if not items:
        return
    region = InkRegion(rgb, box)
    displays = [aligned_parts(item['latex']) if item['kind'] == 'math' else None for item in items]
    row_count = sum(len(parts[1]) if parts else 1 for parts in displays)
    bands = region.line_boxes() if row_count > 1 else []
    if row_count > 1 and len(bands) < row_count:
        # Ignore thin descenders bridging two otherwise separate handwriting rows.
        bands = region.line_boxes(max(2, round(region.ink.shape[1] * .012)))
    if len(bands) != row_count:
        bands = []
    # An OCR word or line can localize a table cell, inline math or annotation
    # even when the detector puts several colors in one recognition region.
    locations = defaultdict(set)
    relation_boxes = set()
    for line in ocr_lines:
        for token in (line, *line.get('words', [])):
            bounds = token['bbox']
            if overlap(region.box, bounds) >= .75 * max(1, (bounds[2]-bounds[0]) * (bounds[3]-bounds[1])):
                key = comparable(token['text'])
                if key:
                    locations[key].add(tuple(bounds))
                    if re.search(r'[<>=≤≥≠]', token['text']):
                        relation_boxes.add(tuple(bounds))

    def match(text, bounds):
        key = comparable(text)
        candidates = [b for b in locations.get(key, ()) if overlap(b, bounds)]
        if candidates or len(key) < 6:
            return candidates[0] if len(candidates) == 1 else None
        similar = {b for word, boxes in locations.items() if abs(len(word) - len(key)) <= 3
                   and SequenceMatcher(None, key, word, autojunk=False).ratio() >= .78
                   for b in boxes if overlap(b, bounds)}
        return next(iter(similar)) if len(similar) == 1 else None

    measured = {}

    def measure(bounds):
        key = tuple(bounds)
        if key not in measured:
            measured[key] = region.color(bounds)
        return measured[key]

    offset = 0
    for item, display in zip(items, displays):
        layout = item['layout']
        count = len(display[1]) if display else 1
        item_bands = bands[offset:offset + count]
        offset += count
        if len(item_bands) == 1:
            layout.setdefault('line_bbox', item_bands[0])
        bounds = layout.get('line_bbox', region.box)
        if item['kind'] == 'math' and item['latex'].count('@') == 1:
            before, after = item['latex'].split('@')
            if before.strip() and all(part.count('{') == part.count('}') for part in (before, after)):
                colors = region.separated_colors()
                if colors:
                    item.pop('latex')
                    item.update(kind='paragraph', same_row=True, segments=[
                        {'latex': before.strip(), 'ink_color': colors[0]},
                        {'text': ' '},
                        {'latex': '@' + after, 'ink_color': colors[1]},
                    ])
                    continue
        if display:
            row_colors = []
            for index, row in enumerate(display[1]):
                label = re.sub(r'\\[A-Za-z]+', '', row)
                row_box = match(label, bounds) or (item_bands[index] if item_bands else None)
                row_colors.append(measure(row_box) if row_box is not None else None)
            if any(color and color != '000000' for color in row_colors):
                item['ink_row_colors'] = row_colors
                continue
        if item['kind'] == 'table':
            segments = [s for row in item['rows'] for cell in row for s in cell]
        elif item['kind'] == 'math':
            segments = [item]
        else:
            segments = item.get('segments', [])
        for segment in segments:
            literal = segment.get('text')
            label = literal if literal is not None else re.sub(r'\\[A-Za-z]+', '', segment['latex'])
            found = match(label, bounds)
            local = found or bounds
            color = measure(local)
            relation_matches = (literal is not None or found not in relation_boxes or
                                re.search(r'[<>=≤≥≠]|\\(?:leq?|geq?|neq?)(?![A-Za-z])', segment['latex']))
            if found and relation_matches and region.highlight(found):
                segment['highlight'] = True
            if literal and len(literal.split()) > 1:
                runs = []
                prefix = re.match(r'^\s*•\s+\S+[.:](?=\s|$)', literal)
                if prefix and not color:
                    # The OCR line can merge the label with the next black word.
                    # Sample the first line only, before a wrapped continuation.
                    first_row = [*bounds]
                    subsequent = [line['bbox'][1] for line in ocr_lines
                                  if bounds[1] + 24 < line['bbox'][1] < bounds[3]
                                  and line['bbox'][0] < bounds[0] + 45]
                    if subsequent:
                        first_row[3] = min(subsequent)
                    leading = region.leading_color(first_row)
                    if leading and leading != '000000':
                        runs.append({'start': prefix.start(), 'end': prefix.end(), 'color': leading})
                for word in re.finditer(r'\S+', literal):
                    if runs and word.start() < runs[-1]['end']:
                        continue
                    found = match(word.group(), local)
                    if found:
                        ink = measure(found)
                        run = {'start': word.start(), 'end': word.end()}
                        if ink and ink != (color or '000000'):
                            run['color'] = ink
                        if region.highlight(found):
                            run['highlight'] = True
                        if len(run) > 2:
                            runs.append(run)
                if runs:
                    segment['ink_runs'] = runs
            if color and color != '000000':
                segment['ink_color'] = color
    recover_leading_arrows(items, rgb, ocr_lines, measure)
