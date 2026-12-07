"""Page-level pen colours and highlighter marks (WP4.1, WP4.2).

The page is flattened (illumination divided out), ink pixels are found, and the
chromatic ink is clustered by hue in CIE Lab into the page's palette: black plus a few
pens.  Every ink pixel gets a palette label, so any box (an OCR word, a line, a slice of a
line) gets its colour by majority vote, and reported colours snap to the palette centre:
one pen gives one colour code across the page.

Highlighter is the opposite of ink: light, chromatic and broad.  It is found against a
large-scale paper estimate, strokes are removed with an opening, and each swath keeps
its own colour (yellow, cyan, pink, green…).
"""
from __future__ import annotations

import cv2
import numpy as np

from recognition.marks import flatten, ink_mask

import colorsys
import os

BLACK = '000000'

# Pen identities and the clear standard colour each is rendered in (``--color-mode standard``, the default).
# ``--color-mode source`` keeps the colour measured from the photo instead.
STANDARD = {'red': 'C62828', 'orange': 'E65100', 'yellow': '9E7C00', 'green': '2E7D32', 'cyan': '00838F',
            'blue': '1E5BC6', 'purple': '7B1FA2', 'pink': 'C2185B'}
HIGHLIGHTER = {'yellow': 'FFF176', 'orange': 'FFCC80', 'red': 'F8BBD0', 'pink': 'F8BBD0', 'green': 'C5E1A5',
               'cyan': '80DEEA', 'blue': '90CAF9', 'purple': 'E1BEE7'}
# Hue (HSV degrees of the measured pen colour) → pen identity.  A colour this desaturated or dark is
# not trusted as a pen: it stays black (better uncoloured than wrongly coloured).
HUES = [(15, 'red'), (45, 'orange'), (70, 'yellow'), (165, 'green'), (200, 'cyan'), (247, 'blue'), (330, 'purple'), (361, 'red')]


def color_mode():
    return os.environ.get('SNAP2NOTES_COLOR_MODE', 'standard')


def identity(source_hex):
    """Pen identity ('black', 'red', 'blue', …) of a colour measured from the photo."""
    r, g, b = (int(source_hex[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < .22 or s < .28:
        return 'black'
    degrees = h * 360
    return next(name for limit, name in HUES if degrees < limit)


def pen_color(source_hex):
    """Rendered colour of a pen: the standard colour of its identity, or the photographed one in source mode."""
    if color_mode() == 'source':
        return source_hex
    name = identity(source_hex)
    return BLACK if name == 'black' else STANDARD[name]


def marker_color(source_hex):
    """Highlighter colour: a standard light marker colour of its hue (any saturation counts: it is light)."""
    if color_mode() == 'source':
        return source_hex
    r, g, b = (int(source_hex[i:i + 2], 16) / 255 for i in (0, 2, 4))
    degrees = colorsys.rgb_to_hsv(r, g, b)[0] * 360
    return HIGHLIGHTER[next(name for limit, name in HUES if degrees < limit)]


def lab(rgb01):
    """float RGB in [0, 1] → float Lab (L 0–100, a/b roughly −128…127)."""
    return cv2.cvtColor(np.ascontiguousarray(rgb01, dtype=np.float32), cv2.COLOR_RGB2LAB)


def hex_rgb(rgb):
    return ''.join(f'{int(round(v)):02X}' for v in np.clip(rgb, 0, 255))


def circular_peaks(histogram, minimum, separation):
    """Indices of local maxima on a circular histogram, strongest first, at least ``separation`` apart."""
    size = len(histogram)
    order = np.argsort(histogram)[::-1]
    peaks = []
    for index in order:
        if histogram[index] < minimum:
            break
        if all(min(abs(index - p), size - abs(index - p)) >= separation for p in peaks):
            peaks.append(int(index))
    return peaks


def ruling(ink):
    """Long straight horizontal or vertical thin lines (notebook ruling, margins, frames)."""
    height, width = ink.shape
    mask = np.uint8(ink)
    found = np.zeros_like(mask)
    for size, kernel in (((width // 12), (3, 1)), ((height // 12), (1, 3))):
        if size < 20:
            continue
        # Thicken across the line first so a slightly tilted line survives the long opening.
        thick = cv2.dilate(mask, np.ones(kernel, np.uint8))
        shape = (1, size) if kernel == (3, 1) else (size, 1)
        lines = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        found |= lines
    return found.astype(bool) & ink


class PagePalette:
    # Lab distance from the page's own black above which an ink pixel is a coloured pen.
    CHROMA = 12.0
    # Hue tolerance (degrees) around a palette centre.
    HUE_WINDOW = 35.0

    def __init__(self, rgb, flat=None, text_boxes=None):
        self.rgb = rgb
        self.flat = flatten(rgb) if flat is None else flat
        values = lab(self.flat)
        self.lightness = values[..., 0]
        self.highlight_labels, self.highlight_colors = self._highlights()
        # Highlighter is light and broad; it is not ink even where its dye is dark in one
        # channel.  Its soft edges (outside the opened swath) are excluded while they are light.
        swath = np.uint8(self.highlight_labels >= 0)
        edge = cv2.dilate(swath, np.ones((7, 7), np.uint8)).astype(bool) & (self.lightness > 60)
        ink = ink_mask(None, self.flat) & ~edge & (self.highlight_labels < 0)
        self.raw_ink = ink
        # Printed ruling and margin lines are long, straight and thin: not handwriting.
        self.ink = ink & ~ruling(ink)
        # Writing on a highlight is tinted by it; it does not describe a pen.
        line = max(9, int(round(min(self.rgb.shape[:2]) / 90)))
        self.tinted = cv2.dilate(swath, np.ones((2 * line + 1, 2 * line + 1), np.uint8)).astype(bool)
        self.a, self.b = values[..., 1], values[..., 2]
        self.points = []        # Lab (a, b) centre per pen
        self.colors = []        # rendered colour per pen, hex (standard colour of its identity)
        self.identities = []    # pen identity per pen: 'red', 'blue', …
        self.balanced = []      # white-balanced core colour per pen, hex
        self.centres = []       # hue centre per pen, degrees
        self.black = (0.0, 0.0)
        self.base = BLACK       # colour reported for the page's most common ink (see ``_base_ink``)
        self.labels = np.zeros(self.ink.shape, np.int16)   # 0 = black, k = pen k, -1 = not ink
        self.labels[~self.ink] = -1
        # The palette is fitted on writing only (OCR text boxes), not on the board frame,
        # magnets or the window behind a whiteboard.
        self.text_boxes = [list(box) for box in text_boxes or []]
        self.text = np.zeros(self.ink.shape, bool)
        for box in text_boxes or []:
            window = self.window(box)
            if window is not None:
                self.text[window] = True
        if not self.text.any():
            self.text[:] = True
        self._fit(values)
        self.boxes = []         # detected frames: {'bbox', 'label'}; see ``find_marks``
        self.excluded = []      # figure regions: their strokes are drawings, not text marks
        self._stroke_reference = None

    def find_marks(self, excluded=()):
        """Detect hand-drawn boxes on this page (colour-separated outlines)."""
        from recognition.marks import detect_boxes
        # Frames are long straight strokes, which ``ink`` drops with the ruling: label all ink.
        labels = np.full(self.raw_ink.shape, -1, np.int16)
        labels[self.raw_ink] = self.classify_many(self.a[self.raw_ink], self.b[self.raw_ink]) if self.points else 0
        # Pens rendered in one colour (two shades of chalk white) draw one frame between them.
        first = {}
        for index, color in enumerate(self.colors, 1):
            target = 0 if color == BLACK else first.setdefault(color, index)
            if target != index:
                labels[labels == index] = target
        self.excluded = [list(box) for box in excluded]
        self.boxes = detect_boxes(self.raw_ink, labels, self.text_boxes, excluded)
        for box in self.boxes:
            box['color'] = self.frame_color(box)
        return self.boxes

    def frame_color(self, box):
        """Colour of a frame's own strokes (it may be a pen used nowhere else on the page)."""
        x1, y1, x2, y2 = box['bbox']
        band = max(3, int(round(.18 * min(x2 - x1, y2 - y1))))
        mask = np.zeros(self.raw_ink.shape, bool)
        mask[y1:y2, x1:x2] = True
        mask[y1 + band:y2 - band, x1 + band:x2 - band] = False
        mask &= self.raw_ink
        if mask.sum() < 10:
            return BLACK
        a, b = float(np.median(self.a[mask])), float(np.median(self.b[mask]))
        color = self.classify(a, b)
        if color == BLACK and np.hypot(a - self.black[0], b - self.black[1]) >= 2 * self.CHROMA:
            pixels = self.rgb[mask].astype(np.float32)
            darkness = pixels.max(axis=1) - pixels.min(axis=1)
            source = hex_rgb(np.median(pixels[darkness >= np.percentile(darkness, 60)], axis=0))
            color = pen_color(source)
        return color

    def box_color(self, span, coverage=.5):
        """Frame colour when a span lies inside a detected box, else None."""
        area = max(1.0, (span[2] - span[0]) * (span[3] - span[1]))
        for box in self.boxes:
            x1, y1, x2, y2 = box['bbox']
            inside = max(0, min(span[2], x2 + 2) - max(span[0], x1 - 2)) * max(0, min(span[3], y2 + 2) - max(span[1], y1 - 2))
            if inside >= coverage * area:
                return box.get('color', BLACK)
        return None

    def underlined(self, span, others):
        from recognition.marks import underlined
        return underlined(self.raw_ink, span, others, [box['bbox'] for box in self.boxes], self.excluded)

    def stroke(self, box):
        """Mean half stroke width (distance transform) of the ink in a box."""
        window = self.window(box)
        if window is None:
            return None
        ink = np.uint8(self.raw_ink[window])
        if ink.sum() < 20:
            return None
        distance = cv2.distanceTransform(np.pad(ink, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        return float(distance[ink > 0].mean())

    def stroke_reference(self):
        if self._stroke_reference is None:
            values = [v for v in (self.stroke(box) for box in self.text_boxes) if v]
            self._stroke_reference = float(np.median(values)) if values else 0.0
        return self._stroke_reference

    def bold(self, box, ratio=1.25):
        """Strokes clearly thicker than the page's writing."""
        value, reference = self.stroke(box), self.stroke_reference()
        return bool(value and reference and value >= ratio * reference)

    # ------------------------------------------------------------------ pens
    def _fit(self, values):
        total = int(self.ink.sum())
        if total < 200:
            return
        a, b = values[..., 1][self.ink], values[..., 2][self.ink]
        writing = self.text[self.ink] & ~self.tinted[self.ink]
        core = writing & (self.lightness[self.ink] <= np.percentile(self.lightness[self.ink][writing], 60))
        # The most common pen is the page's black: on a whiteboard a bluish grey, on yellowed
        # paper a warm one.  Colour is measured from it, not from neutral grey.
        histogram, a_edges, b_edges = np.histogram2d(a[core], b[core], bins=64, range=[[-64, 64], [-64, 64]])
        histogram = cv2.GaussianBlur(histogram, (0, 0), 1.5)
        i, j = np.unravel_index(histogram.argmax(), histogram.shape)
        a0, b0 = (a_edges[i] + a_edges[i + 1]) / 2, (b_edges[j] + b_edges[j + 1]) / 2
        if np.hypot(a0, b0) > 25:
            a0, b0 = 0.0, 0.0       # the most common ink is itself a strong colour: measure from neutral
        else:
            self.base = self._base_ink(values, writing)
        self.black = (float(a0), float(b0))
        da, db = a - a0, b - b0
        distance = np.hypot(da, db)
        hues = (np.degrees(np.arctan2(db, da)) + 360) % 360
        chromatic = distance >= self.CHROMA
        fitted = chromatic & writing
        if fitted.sum() < max(60, .004 * writing.sum()):
            return
        weights = np.minimum(distance[fitted], 60)
        histogram = np.bincount((hues[fitted] // 5).astype(int) % 72, weights=weights, minlength=72)
        smooth = np.convolve(np.pad(histogram, 2, mode='wrap'), np.ones(5) / 5, mode='valid')
        minimum = max(40.0 * 14, .02 * smooth.sum())
        ink_rgb = self.rgb[self.ink]
        for peak in circular_peaks(smooth, minimum, 9):
            centre = peak * 5 + 2.5
            members = fitted & (np.abs((hues - centre + 180) % 360 - 180) <= self.HUE_WINDOW)
            if members.sum() < 40:
                continue
            centre = float((np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hues[members]))))) + 360) % 360)
            members = fitted & (np.abs((hues - centre + 180) % 360 - 180) <= self.HUE_WINDOW)
            strength = distance[members]
            strong = strength >= np.percentile(strength, 60)
            core = ink_rgb[members][strong].astype(np.float32)
            if np.median(self.lightness[self.ink][members][strong]) > 80:
                continue        # too light for a pen: highlighter residue or paper texture
            pa, pb = float(np.median(a[members][strong])), float(np.median(b[members][strong]))
            self.points.append((pa, pb))
            self.centres.append(centre)
            source = hex_rgb(np.median(core, axis=0))
            # Identity from the illumination- and white-balance-corrected strokes: a whiteboard's blue
            # cast or warm paper does not change which pen it is.
            balanced = hex_rgb(np.median(self.flat[self.ink][members][strong], axis=0) * 255)
            self.balanced.append(balanced)
            self.identities.append(identity(balanced))
            self.colors.append(source if color_mode() == 'source' else
                               (BLACK if self.identities[-1] == 'black' else STANDARD[self.identities[-1]]))
        if self.base != BLACK:
            # A pen of the base ink's own hue (its darkest strokes) is the same pen.
            self.colors = [self.base if abs((centre - self.base_hue + 180) % 360 - 180) <= self.HUE_WINDOW else color
                           for centre, color in zip(self.centres, self.colors)]
        if not self.centres:
            return
        self.labels[self.ink] = self.classify_many(a, b)

    BASE_HUES = (200.0, 330.0)

    def _base_ink(self, values, writing):
        """Colour of the page's main ink when it is a dark blue or violet pen, else black.

        A navy marker or blue ballpoint photographed dimly washes out to grey at its edges, so
        the mode of all ink pixels is near neutral and the pen would be reported as black.  Its
        stroke cores (the darkest tenth and quarter of the writing) keep the dye's hue.  Only blue to
        violet hues are trusted: warm or green casts come from paper, board or lighting.
        """
        lightness = self.lightness[self.ink][writing]
        if lightness.size < 200:
            return BLACK
        cores = []
        for share in (10, 25):
            dark = lightness <= np.percentile(lightness, share)
            a = float(np.median(values[..., 1][self.ink][writing][dark]))
            b = float(np.median(values[..., 2][self.ink][writing][dark]))
            cores.append((a, b, np.hypot(a, b), (np.degrees(np.arctan2(b, a)) + 360) % 360))
        # Both the darkest tenth and quarter must carry the hue: one pen, not a few dark words.
        if not all(c >= self.CHROMA and self.BASE_HUES[0] <= h <= self.BASE_HUES[1] for _, _, c, h in cores):
            return BLACK
        # A bluish board or bluish light tints black ink the same way: then trust nothing.
        paper = lab(self.rgb[~self.raw_ink][::7].astype(np.float32)[None] / 255)[0]
        pa, pb = float(np.median(paper[:, 1])), float(np.median(paper[:, 2]))
        if np.hypot(pa, pb) >= 4 and self.BASE_HUES[0] <= (np.degrees(np.arctan2(pb, pa)) + 360) % 360 <= self.BASE_HUES[1]:
            return BLACK
        a, b, chroma, hue = cores[1]
        self.base_hue = float(hue)
        # Report a readable pen colour of that hue (the photographed core is near black).
        scale = max(chroma, 45.0) / chroma
        rgb = cv2.cvtColor(np.float32([[[35.0, a * scale, b * scale]]]), cv2.COLOR_LAB2RGB)[0, 0]
        return pen_color(hex_rgb(np.clip(rgb, 0, 1) * 255))

    def classify_many(self, a, b):
        """Vectorised ``classify``: 0 for black, k for pen k."""
        a0, b0 = self.black
        best = np.zeros(np.shape(a), np.int16)
        score = np.full(np.shape(a), .42)
        for index, (pa, pb) in enumerate(self.points, 1):
            da, db = pa - a0, pb - b0
            length = da * da + db * db
            if length <= 0:
                continue
            projection = ((a - a0) * da + (b - b0) * db) / length
            across = np.abs((a - a0) * db - (b - b0) * da) / np.sqrt(length)
            take = (projection > score) & (across <= .6 * np.sqrt(length))
            best[take], score[take] = index, projection[take]
        return best

    def window(self, box):
        height, width = self.rgb.shape[:2]
        x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
        x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
        if x2 <= x1 or y2 <= y1:
            return None
        return np.s_[y1:y2, x1:x2]

    def votes(self, box):
        """Ink pixel counts per label inside a box: index 0 black, k pen k."""
        window = self.window(box)
        if window is None:
            return np.zeros(len(self.colors) + 1, int)
        labels = self.labels[window]
        labels = labels[labels >= 0]
        return np.bincount(labels, minlength=len(self.colors) + 1)

    def color(self, box, minimum=12):
        """Palette colour of the ink in a box (``'000000'`` for black), or None without ink.

        The box's median ink colour is assigned to the nearest of the page's black and its
        pens (in Lab a/b), so a pen's faint stroke centres and JPEG fringes do not matter.
        """
        window = self.window(box)
        if window is None:
            return None
        ink = self.ink[window]
        if ink.sum() < minimum:
            return None
        if not self.points:
            return self.base
        a, b = float(np.median(self.a[window][ink])), float(np.median(self.b[window][ink]))
        color = self.classify(a, b)
        if color in self.colors and color != self.base and self.tinted[window][ink].mean() > .3:
            # Writing over a highlight carries its tint: a pen of the highlight's hue is black ink.
            tint = self.highlight_hue(box)
            if tint is not None and abs((self.centres[self.colors.index(color)] - tint + 180) % 360 - 180) < 45:
                return self.base
        return color

    def classify(self, a, b):
        """Nearest pen along its direction from black; faint strokes still reach their pen."""
        a0, b0 = self.black
        best, score = 0, .42
        for index, (pa, pb) in enumerate(self.points, 1):
            da, db = pa - a0, pb - b0
            length = da * da + db * db
            if length <= 0:
                continue
            projection = ((a - a0) * da + (b - b0) * db) / length
            across = abs((a - a0) * db - (b - b0) * da) / np.sqrt(length)
            if projection > score and across <= .6 * np.sqrt(length):
                best, score = index, projection
        return self.colors[best - 1] if best else self.base

    # ------------------------------------------------------------------ highlighter
    def _highlights(self):
        height, width = self.rgb.shape[:2]
        labels = np.full((height, width), -1, np.int16)
        if min(height, width) < 40:
            return labels, []
        rgb = self.rgb.astype(np.float32) / 255
        # Paper estimate on a scale far larger than any swath: a coarse median.
        scale = 8
        small = cv2.resize(self.rgb, (max(1, width // scale), max(1, height // scale)), interpolation=cv2.INTER_AREA)
        # Half the page: a swath (even a tall one on a small photo) never dominates the median.
        size = max(3, (min(small.shape[:2]) // 2) | 1)
        size = min(size, 255 if size % 2 else 254)
        paper = cv2.medianBlur(small, size if size % 2 else size + 1)
        paper = cv2.resize(paper, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        own, base = lab(rgb), lab(paper)
        delta_a, delta_b = own[..., 1] - base[..., 1], own[..., 2] - base[..., 2]
        shift = np.hypot(delta_a, delta_b)
        light = own[..., 0] >= base[..., 0] - 22
        own_chroma = np.hypot(own[..., 1], own[..., 2])
        candidate = (shift >= 16) & (own_chroma >= 18) & light
        line = max(9, int(round(min(height, width) / 90)))
        candidate = cv2.morphologyEx(np.uint8(candidate), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        swath = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (line, line)))
        count, components, stats, _ = cv2.connectedComponentsWithStats(swath, connectivity=8)
        colors, hue_list = [], []
        minimum_area = (2.5 * line) ** 2
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < minimum_area or h < line or w < 2 * line:
                continue
            # A swath lies on the page; huge areas are coloured paper, screens or sky.
            if area > .25 * height * width:
                continue
            mask = components == index
            pixels = self.rgb[mask].astype(np.float32)
            hues = (np.degrees(np.arctan2(delta_b[mask], delta_a[mask])) + 360) % 360
            consistency = np.abs(np.mean(np.exp(1j * np.radians(hues))))
            if consistency < .8:
                continue
            labels[mask] = len(colors)
            colors.append(marker_color(hex_rgb(np.median(pixels, axis=0))))
            hue_list.append(float((np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hues))))) + 360) % 360))
        # One highlighter gives one colour: swaths of similar hue share the first one's code.
        for index in range(1, len(colors)):
            for earlier in range(index):
                if abs((hue_list[index] - hue_list[earlier] + 180) % 360 - 180) < 20:
                    colors[index], hue_list[index] = colors[earlier], hue_list[earlier]
                    break
        self.hues = hue_list
        return labels, colors

    def highlight_hue(self, box):
        window = self.window(box)
        if window is None or not self.highlight_colors:
            return None
        labels = self.highlight_labels[window]
        marked = labels[labels >= 0]
        if not marked.size:
            # Near a swath: use the closest one in the box's neighbourhood.
            return None if not hasattr(self, 'hues') else self._nearby_hue(window)
        return self.hues[int(np.bincount(marked).argmax())]

    def _nearby_hue(self, window):
        rows, cols = window
        pad = 2 * max(1, rows.stop - rows.start)
        area = self.highlight_labels[max(0, rows.start - pad):rows.stop + pad, max(0, cols.start - pad):cols.stop + pad]
        marked = area[area >= 0]
        return self.hues[int(np.bincount(marked).argmax())] if marked.size else None

    def highlight(self, box, coverage=.3):
        """Highlighter colour behind a box, or None."""
        window = self.window(box)
        if window is None or not self.highlight_colors:
            return None
        labels = self.highlight_labels[window]
        marked = labels[labels >= 0]
        if marked.size < coverage * labels.size:
            return None
        return self.highlight_colors[int(np.bincount(marked).argmax())]
