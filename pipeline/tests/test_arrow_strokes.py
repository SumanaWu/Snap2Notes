"""M4: annotation arrows from pixels, their attachment and export; margin notes."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export.latex_content import make_tex
from export.markdown_content import make_markdown
from export.note_ir import arrow_marks, with_arrow_glyphs
from recognition.arrow_strokes import attach_arrows, detect_arrows, direction_glyph
from recognition.ink_palette import PagePalette
from reconstruction.document_layout import merge_margin_notes


def page_with_arrow(head=True, colour=(40, 90, 200)):
    image = np.full((400, 600, 3), 250, np.uint8)
    cv2.putText(image, 'source words', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
    cv2.putText(image, 'target words', (330, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
    cv2.putText(image, 'blue note', (20, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 2)
    if head:
        cv2.arrowedLine(image, (120, 110), (360, 285), colour, 4, tipLength=.12)
    else:
        cv2.line(image, (120, 110), (360, 285), colour, 4)
    words = [([15, 50, 120, 92], 'source'), ([130, 50, 250, 92], 'words'),
             ([325, 300, 435, 342], 'target'), ([445, 300, 560, 342], 'words')]
    lines = [{'bbox': [15, 50, 250, 92], 'text': 'source words'}, {'bbox': [325, 300, 560, 342], 'text': 'target words'},
             {'bbox': [15, 350, 200, 392], 'text': 'blue note'}]
    words.append(([15, 350, 200, 392], 'blue note'))
    return image, words, lines


class ArrowTests(unittest.TestCase):
    def test_direction_glyphs(self):
        self.assertEqual(direction_glyph(1, 0), '→')
        self.assertEqual(direction_glyph(0, 1), '↓')
        self.assertEqual(direction_glyph(-1, 1), '↙')
        self.assertEqual(direction_glyph(1, -1), '↗')

    def test_arrow_found_with_head_direction_and_colour(self):
        image, words, lines = page_with_arrow()
        palette = PagePalette(image, None, [l['bbox'] for l in lines])
        arrows = detect_arrows(palette, words, [], [], 42)
        self.assertEqual(len(arrows), 1)
        arrow = arrows[0]
        self.assertGreater(arrow['head'][0], arrow['tail'][0])
        self.assertGreater(arrow['head'][1], arrow['tail'][1])
        self.assertNotEqual(arrow['color'], '000000')

    def test_plain_line_is_not_an_arrow(self):
        image, words, lines = page_with_arrow(head=False)
        palette = PagePalette(image, None, [l['bbox'] for l in lines])
        self.assertEqual(detect_arrows(palette, words, [], [], 42), [])

    def test_attach_to_items(self):
        items = [{'kind': 'paragraph', 'segments': [{'text': 'source words'}], 'layout': {'region': 'a', 'bbox': [15, 50, 250, 92], 'line_bbox': [15, 50, 250, 92]}},
                 {'kind': 'paragraph', 'segments': [{'text': 'target words'}], 'layout': {'region': 'b', 'bbox': [325, 300, 560, 342], 'line_bbox': [325, 300, 560, 342]}}]
        arrow = {'tail': [120, 110], 'head': [360, 285], 'bbox': [118, 108, 362, 290], 'shape': 'straight', 'bend': 0, 'color': '2850C8', 'length': 297}
        [found] = attach_arrows(items, [arrow], 42)
        self.assertEqual((found['from'], found['to'], found['glyph']), (0, 1, '↘'))
        self.assertIn('from_box', found['layout'])


class ArrowExportTests(unittest.TestCase):
    def content(self):
        items = [{'kind': 'paragraph', 'segments': [{'text': 'source words'}], 'layout': {'region': 'a', 'bbox': [15, 50, 250, 92], 'line_bbox': [15, 50, 250, 92]}},
                 {'kind': 'math', 'latex': 'x^2', 'layout': {'region': 'b', 'bbox': [325, 300, 560, 342]}}]
        arrow = {'kind': 'annotation_arrow', 'from': 0, 'to': 1, 'from_side': 'end', 'to_side': 'start', 'glyph': '↘',
                 'shape': 'curve', 'bend': .2, 'style': {'color': '2850C8'},
                 'layout': {'bbox': [118, 108, 362, 290], 'tail': [250, 90], 'head': [330, 300]}}
        return {'schema': 'note-ir-3', 'pages': [{'items': items, 'source_size': [600, 400], 'annotations': [arrow]}]}

    def test_latex_draws_overlay_between_anchors(self):
        tex = make_tex(self.content())
        self.assertIn(r'\usepackage{tikz}', tex)
        for name in ('snp0i0s', 'snp0i0e', 'snp0i1s', 'snp0i1e'):
            self.assertIn(r'\coordinate(' + name + ')', tex)
        self.assertIn('remember picture,overlay]', tex)
        self.assertIn('snp0i0e) to[bend', tex)

    def test_markdown_and_word_show_glyphs(self):
        markdown = make_markdown(self.content())
        self.assertIn('source words', markdown)
        self.assertIn('↘', markdown)
        self.assertIn(r'\searrow x^2', markdown)
        marks = arrow_marks(self.content()['pages'][0])
        self.assertEqual(with_arrow_glyphs({'kind': 'math', 'latex': 'y'}, marks[1])['latex'], r'\searrow y')


class MarginNoteTests(unittest.TestCase):
    def test_stacked_coloured_words_at_edge_become_one_note(self):
        def paragraph(text, colour=None, x=10):
            segment = {'text': text, **({'style': {'color': colour}} if colour else {})}
            return {'kind': 'paragraph', 'segments': [segment], 'layout': {'region': 'r', 'bbox': [x, 0, x + 100, 40], 'line_bbox': [x, 0, x + 100, 40]}}
        items = [paragraph('13 bit VA, 1K byte mem'), paragraph('Virtual', '2D7352'), paragraph('address', '2D7352'), paragraph('VA')]
        merged = merge_margin_notes(items, 900)
        self.assertEqual([i['kind'] for i in merged], ['paragraph', 'margin_note', 'paragraph'])
        self.assertEqual(merged[1]['segments'][0]['text'], 'Virtual address')
        # A coloured line in the middle of the page, or a single line, stays a paragraph.
        self.assertEqual(len(merge_margin_notes([paragraph('a'), paragraph('Note', 'C02212', 400), paragraph('here', 'C02212', 400), paragraph('b')], 900)), 4)
        self.assertEqual(len(merge_margin_notes([paragraph('a'), paragraph('Note', 'C02212'), paragraph('b')], 900)), 3)


if __name__ == '__main__':
    unittest.main()
