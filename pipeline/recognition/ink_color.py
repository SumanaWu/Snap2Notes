"""Measure pen colors on the rectified RGB image, in the same coordinates as OCR."""
import re
from collections import defaultdict
from difflib import SequenceMatcher

import cv2
import numpy as np

from recognition.image_geometry import clip_box
from recognition.annotation_arrows import recover_leading_arrows
from reconstruction.document_layout import aligned_parts, comparable, overlap, source_rows

BLACK = '000000'


class InkRegion:
    def __init__(self, rgb, box, palette=None):
        self.palette = palette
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
        if self.palette is not None:
            return self.palette.highlight(box)
        left, top, right, bottom = self.box
        x1, y1, x2, y2 = box
        crop = self.rgb[max(top, int(y1))-top:min(bottom, int(np.ceil(y2)))-top,
                        max(left, int(x1))-left:min(right, int(np.ceil(x2)))-left]
        if not crop.size:
            return False
        hue, saturation, value = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
        yellow = (hue >= 20) & (hue <= 39) & (saturation >= 75) & (value >= 180)
        return bool(yellow.mean() > .22)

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
        if self.palette is not None:
            # Page palette: the colour snaps to one code per pen across the page.
            return self.palette.color(box)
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


def _tokens(bounds, ocr_lines):
    """OCR words (or whole lines without word boxes) whose centre lies in the item box."""
    x1, y1, x2, y2 = bounds
    pad = .25 * (y2 - y1) if y2 > y1 else 0
    tokens = []
    for line in ocr_lines:
        for word in line.get('words') or [line]:
            box = word['bbox']
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if x1 - pad <= cx <= x2 + pad and y1 - pad <= cy <= y2 + pad:
                tokens.append((box, word['text']))
    # Reading order: rows by centre, then left to right.
    tokens.sort(key=lambda token: ((token[0][1] + token[0][3]) / 2, token[0][0]))
    rows, ordered = [], []
    for token in tokens:
        cy = (token[0][1] + token[0][3]) / 2
        height = token[0][3] - token[0][1]
        if rows and abs(cy - rows[-1][0]) < .5 * max(height, rows[-1][1]):
            rows[-1][2].append(token)
        else:
            rows.append([cy, height, [token]])
    for _, _, row in rows:
        ordered.extend(sorted(row, key=lambda token: token[0][0]))
    return ordered


def positional_ink(item, bounds, ocr_lines, palette):
    """Colour and highlight each transcribed word from the pixels where it was written (WP4.1).

    Transcribed characters are aligned to the OCR characters of the item's lines; each OCR
    character has a position inside its word box, so every transcribed word (and every
    inline formula) gets a box on the page even when the OCR spelled it differently.
    Returns False when too little of the text can be placed (the caller falls back).
    """
    tokens = _tokens(bounds, ocr_lines)
    others = [word['bbox'] for line in ocr_lines for word in (line.get('words') or [line])]
    ocr_keys, ocr_boxes = [], []
    for box, text in tokens:
        keys = comparable(text)
        width = (box[2] - box[0]) / max(1, len(keys))
        for index, key in enumerate(keys):
            ocr_keys.append(key)
            ocr_boxes.append([box[0] + index * width, box[1], box[0] + (index + 1) * width, box[3]])
    # Words of the transcription: (segment index, start, end, comparable characters).
    words = []
    for index, segment in enumerate(item['segments']):
        if 'latex' in segment:
            words.append((index, None, None, comparable(re.sub(r'\\[A-Za-z]+', '', segment['latex']))))
        else:
            for match in re.finditer(r'\S+', segment.get('text', '')):
                words.append((index, match.start(), match.end(), comparable(match.group())))
    keys = ''.join(word[3] for word in words)
    if not ocr_keys or not keys:
        return False
    matcher = SequenceMatcher(None, keys, ''.join(ocr_keys), autojunk=False)
    placed = [None] * len(keys)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            placed[block.a + offset] = ocr_boxes[block.b + offset]
    if sum(box is not None for box in placed) < .5 * len(keys):
        return False
    results = []
    position = 0
    for index, start, end, chars in words:
        boxes = [box for box in placed[position:position + len(chars)] if box is not None]
        span = None
        if boxes and len(boxes) >= .34 * len(chars):
            # A word placed on two OCR rows keeps the row holding most of it.
            rows = {}
            for box in boxes:
                rows.setdefault(round(box[1]), []).append(box)
            boxes = max(rows.values(), key=len)
            span = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        position += len(chars)
        style = {}
        if span:
            color = palette.color(span)
            if color and color != BLACK:
                style['color'] = color
            marked = palette.highlight(span)
            if marked:
                style['highlight'] = marked
            frame = palette.box_color(span)
            if frame:
                style['box'] = {'color': frame}
            if start is not None and len(chars) >= 2 and palette.underlined(span, others):
                style['underline'] = True
        results.append([index, start, end, style, span])
    # A word that could not be placed takes the style of its placed neighbours when they agree.
    for number, result in enumerate(results):
        if result[4]:
            continue
        before = next((r for r in reversed(results[:number]) if r[4]), None)
        after = next((r for r in results[number + 1:] if r[4]), None)
        sides = [side for side in (before, after) if side]
        if sides and all(side[3] == sides[0][3] for side in sides):
            result[3] = {k: v for k, v in sides[0][3].items() if k != 'underline'}
    for index, segment in enumerate(item['segments']):
        mine = [result for result in results if result[0] == index]
        # Bold is taken from the transcription only when the strokes agree (WP4.5).
        if (segment.get('style') or {}).get('bold'):
            spans = [r[4] for r in mine if r[4]]
            thick = spans and sum(palette.bold(span) for span in spans) > len(spans) / 2
            if not thick:
                segment['style'] = {k: v for k, v in segment['style'].items() if k != 'bold'}
                if not segment['style']:
                    segment.pop('style')
        if not any(r[3] for r in mine):
            continue
        uniform = len({repr(sorted(r[3].items())) for r in mine}) == 1
        if 'latex' in segment or uniform:
            apply_style(segment, mine[0][3])
            continue
        runs = []
        for _, start, end, style, _ in mine:
            if not style:
                continue
            if runs and runs[-1]['style'] == style and not segment['text'][runs[-1]['end']:start].strip():
                runs[-1]['end'] = end            # the space between two marked words takes their style
            else:
                runs.append({'start': start, 'end': end, 'style': style})
        segment['ink_runs'] = [{'start': run['start'], 'end': run['end'], **run['style']} for run in runs]
    return True


def top_level_relations(latex):
    """Offsets of top-level '=' (outside braces and environments) in a formula."""
    if r'\begin' in latex or r'\\' in latex:
        return []
    depth, found = 0, []
    for match in re.finditer(r'\\[A-Za-z]+|\\.|.', latex, re.S):
        token = match.group()
        if token in ('{', '(', '['):
            depth += 1
        elif token in ('}', ')', ']'):
            depth -= 1
        elif token == '=' and depth == 0:
            found.append(match.start())
    return found


def frame_math(item, bounds, palette):
    """A detected box around a displayed formula, or around one side of its relation."""
    width = max(1.0, bounds[2] - bounds[0])
    area = width * max(1.0, bounds[3] - bounds[1])
    for box in palette.boxes:
        x1, y1, x2, y2 = box['bbox']
        inside = max(0, min(bounds[2], x2) - max(bounds[0], x1)) * max(0, min(bounds[3], y2) - max(bounds[1], y1))
        color = box.get('color', BLACK)
        if inside >= .5 * area or (x1 <= bounds[0] + .05 * width and x2 >= bounds[2] - .05 * width and inside > .3 * area):
            item['style'] = {**(item.get('style') or {}), 'box': {'color': color}}
            return
        if inside < .12 * area or (y2 - y1) < .5 * (bounds[3] - bounds[1]):
            continue
        # One side of "lhs = rhs": the frame ends (or starts) where a top-level '=' sits,
        # judged by the share of the formula's letters before it.
        latex = item['latex']
        letters = len(comparable(re.sub(r'\\[A-Za-z]+', '', latex))) or 1
        left, right = (x1 - bounds[0]) / width, (x2 - bounds[0]) / width
        for split in top_level_relations(latex):
            share = len(comparable(re.sub(r'\\[A-Za-z]+', '', latex[:split]))) / letters
            if left < .1 and abs(right - share) < .15:
                item['latex'] = r'\boxed{' + latex[:split].strip() + '} ' + latex[split:]
            elif right > .9 and abs(left - share) < .15:
                item['latex'] = latex[:split + 1] + r' \boxed{' + latex[split + 1:].strip() + '}'
            else:
                continue
            item['style'] = {**(item.get('style') or {}), 'box': {'color': color, 'part': True}}
            return


def apply_style(segment, style):
    """Write a measured style onto a segment (colour and highlight in their legacy fields)."""
    if style.get('color'):
        segment['ink_color'] = style['color']
    if style.get('highlight'):
        segment['highlight'] = style['highlight']
    extra = {k: v for k, v in style.items() if k not in ('color', 'highlight')}
    if extra:
        segment['style'] = {**(segment.get('style') or {}), **extra}


def annotate_ink(items, rgb, box, ocr_lines, palette=None):
    if not items:
        return
    region = InkRegion(rgb, box, palette)
    displays = [aligned_parts(item['latex']) if item['kind'] == 'math' else None for item in items]
    row_count = sum(len(parts[1]) if parts else 1 for parts in displays)
    bands = region.line_boxes() if row_count > 1 else []
    if row_count > 1 and len(bands) < row_count:
        # Ignore thin descenders bridging two otherwise separate handwriting rows.
        bands = region.line_boxes(max(2, round(region.ink.shape[1] * .012)))
    if len(bands) != row_count and row_count > 1:
        # The OCR rows of the region, when they count the same lines as the transcription.
        rows = [row['bbox'] for row in source_rows(box, ocr_lines)]
        bands = rows if len(rows) == row_count else []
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
        if palette is not None and item['kind'] == 'math' and ('line_bbox' in layout or len(items) == 1):
            frame_math(item, layout.get('line_bbox') or list(region.box), palette)
        if display:
            row_colors = []
            for index, row in enumerate(display[1]):
                label = re.sub(r'\\[A-Za-z]+', '', row)
                row_box = match(label, bounds) or (item_bands[index] if item_bands else None)
                row_colors.append(measure(row_box) if row_box is not None else None)
            if any(color and color != '000000' for color in row_colors):
                item['ink_row_colors'] = row_colors
                continue
        if palette is not None and item['kind'] in ('paragraph', 'heading') and positional_ink(item, bounds, ocr_lines, palette):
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
            marked = region.highlight(found) if found and relation_matches else None
            if marked:
                segment['highlight'] = marked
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
                        marked = region.highlight(found)
                        if marked:
                            run['highlight'] = marked
                        if len(run) > 2:
                            runs.append(run)
                if runs:
                    segment['ink_runs'] = runs
            if color and color != '000000':
                segment['ink_color'] = color
    recover_leading_arrows(items, rgb, ocr_lines, measure)
