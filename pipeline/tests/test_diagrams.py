"""Figure redrawing (WP5): classification, regularisation, self-check and exports."""
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import cv2
import numpy as np

from export.latex_content import make_tex
from export.markdown_content import make_markdown
from export.scene_export import scene_png, scene_svg, scene_tikz
from recognition.diagrams import correct_words, dividers, page_lines, rectangles, vectorize

LINE = 30


def wobbly_line(canvas, a, b, seed, value=1, amplitude=1.2):
    """A hand-drawn straight stroke: small sideways wobble, 2 px wide."""
    rng = np.random.default_rng(seed)
    a, b = np.array(a, float), np.array(b, float)
    length = np.hypot(*(b - a))
    normal = np.array([-(b - a)[1], (b - a)[0]]) / max(1, length)
    steps = max(2, int(length / 25))
    points = [a + (b - a) * t + normal * rng.normal(0, amplitude) for t in np.linspace(0, 1, steps)]
    points[0], points[-1] = a, b
    cv2.polylines(canvas, [np.int32(points)], False, value, 2)


def bitfield_image():
    ink = np.zeros((200, 320), np.uint8)
    # Two boxes, one above the other, each split by one divider.
    for y1, y2, x1, x2, split, seed in ((20, 60, 20, 260, 140, 1), (120, 162, 60, 300, 170, 2)):
        wobbly_line(ink, (x1, y1), (x2, y1 + 2), seed)
        wobbly_line(ink, (x1, y2), (x2, y2 - 1), seed + 10)
        wobbly_line(ink, (x1, y1), (x1 + 1, y2), seed + 20)
        wobbly_line(ink, (x2, y1 + 2), (x2 - 1, y2 - 1), seed + 30)
        wobbly_line(ink, (split, y1), (split + 1, y2), seed + 40)
        # Digits in the cells: short strokes away from the sides.
        cv2.putText(ink, '8', ((x1 + split) // 2 - 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, .8, 1, 2)
        cv2.putText(ink, '9', ((split + x2) // 2 - 8, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, .8, 1, 2)
    # A down arrow between the boxes.
    wobbly_line(ink, (150, 66), (150, 114), 7)
    wobbly_line(ink, (142, 104), (150, 114), 8)
    wobbly_line(ink, (158, 104), (150, 114), 9)
    words = [{'text': '8', 'bbox': [70, 30, 90, 55]}, {'text': '9', 'bbox': [190, 30, 210, 55]},
             {'text': '8', 'bbox': [105, 130, 125, 158]}, {'text': '9', 'bbox': [225, 130, 245, 158]}]
    return ink.astype(bool), words


def axes_image():
    ink = np.zeros((300, 300), np.uint8)
    origin = (80, 200)
    for end, seed in (((280, 200), 1), ((80, 20), 2), ((10, 290), 3)):
        wobbly_line(ink, origin, end, seed, amplitude=.5)
        direction = np.array(end, float) - origin
        direction /= np.hypot(*direction)
        normal = np.array([-direction[1], direction[0]])
        for side in (1, -1):
            wobbly_line(ink, end, tuple(np.array(end) - 10 * direction + side * 6 * normal), seed + 5)
    t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    curve = np.stack([190 + 60 * np.cos(t), 245 + 28 * np.sin(t) * (1 - .3 * np.cos(2 * t))], axis=1)
    cv2.polylines(ink, [np.int32(curve)], True, 1, 2)
    cv2.putText(ink, 'y', (284, 215), cv2.FONT_HERSHEY_SIMPLEX, .8, 1, 2)
    return ink.astype(bool)


class DiagramTest(unittest.TestCase):
    def test_figure_labels_are_checked_against_the_page_words(self):
        words = [{'text': 'Vintual', 'bbox': [0, 0, 1, 1]}, {'text': 'Offset', 'bbox': [0, 0, 1, 1]},
                 {'text': 'PAGES', 'bbox': [0, 0, 1, 1]}, {'text': 'frame', 'bbox': [0, 0, 1, 1]}]
        fixed = correct_words(words, {'virtual', 'offset', 'pages', 'frames', 'framed'})
        self.assertEqual([w['text'] for w in fixed], ['Virtual', 'Offset', 'PAGES', 'frame'])
        self.assertEqual(fixed[0]['ocr_text'], 'Vintual')      # two candidates: "frame" is left alone

    def test_bitfield_boxes_are_regularised(self):
        ink, words = bitfield_image()
        boxes = rectangles(ink, LINE)
        self.assertEqual(len(boxes), 2)
        self.assertEqual([len(dividers(b, LINE)) for b in boxes], [1, 1])
        scene, reason = vectorize(None, ink, np.zeros(ink.shape, np.int16), [], words, LINE)
        self.assertEqual(reason, 'ok')
        self.assertEqual(scene['type'], 'bitfield')
        cells = [e for e in scene['elements'] if e['type'] == 'cells']
        self.assertEqual([[c['text'] for c in e['cells']] for e in cells], [['8', '9'], ['8', '9']])
        arrows = [e for e in scene['elements'] if e['type'] == 'arrow']
        self.assertEqual(len(arrows), 1)
        self.assertLess(arrows[0]['from'][1], arrows[0]['to'][1])

    def test_word_across_a_divider_is_split(self):
        ink, _ = bitfield_image()
        words = [{'text': 'VF#Page', 'bbox': [40, 28, 250, 56]}]
        scene, _ = vectorize(None, ink, np.zeros(ink.shape, np.int16), [], words, LINE)
        first = [e for e in scene['elements'] if e['type'] == 'cells'][0]
        self.assertEqual([c['text'] for c in first['cells']], ['VF#', 'Page'])

    def test_axes_plot_with_curve(self):
        ink = axes_image()
        scene, reason = vectorize(None, ink, np.zeros(ink.shape, np.int16), [], [], LINE)
        self.assertEqual(reason, 'ok', reason)
        self.assertEqual(scene['type'], 'axes_plot')
        kinds = [e['type'] for e in scene['elements']]
        self.assertEqual(sum(e.get('axis', False) for e in scene['elements']), 3)
        self.assertIn('closed_curve', kinds)
        self.assertIn('patch', kinds)  # the "y" stays as written

    def test_scribble_keeps_the_crop(self):
        rng = np.random.default_rng(3)
        ink = np.zeros((200, 200), np.uint8)
        points = np.cumsum(rng.normal(0, 8, (60, 2)), axis=0) + 100
        cv2.polylines(ink, [np.int32(np.clip(points, 0, 199))], False, 1, 2)
        scene, reason = vectorize(None, ink.astype(bool), np.zeros(ink.shape, np.int16), [], [], LINE)
        self.assertIsNone(scene)

    def test_page_ruling_is_removed(self):
        ink = np.zeros((300, 600), bool)
        ink[100:102, :] = True
        ink[50:70, 200:203] = True
        lines = page_lines(ink)
        self.assertTrue(lines[100:102].all())
        self.assertFalse(lines[50:70, 200:203].any())

    def test_exports(self):
        ink, words = bitfield_image()
        scene, _ = vectorize(None, ink, np.zeros(ink.shape, np.int16), [], words, LINE)
        size = [ink.shape[1], ink.shape[0]]
        tikz = scene_tikz(scene, size, .5)
        self.assertIn(r'\begin{tikzpicture}', tikz)
        self.assertIn(r'rectangle', tikz)
        ElementTree.fromstring(scene_svg(scene, size))
        with tempfile.TemporaryDirectory() as folder:
            image = scene_png(scene, size, Path(folder))
            self.assertEqual(image.size, (size[0] * 4, size[1] * 4))
            page = {'items': [{'kind': 'diagram', 'diagram_type': 'bitfield', 'scene': scene, 'size': size,
                               'path': 'figures/p001_001_vector.png', 'width_fraction': .5}]}
            tex = make_tex({'pages': [page]})
            self.assertIn(r'\usepackage{tikz}', tex)
            self.assertIn(r'\begin{tikzpicture}', tex)
            self.assertIn('![Diagram](figures/p001_001_vector.png)', make_markdown({'pages': [page]}))


if __name__ == '__main__':
    unittest.main()
