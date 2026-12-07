"""Page palette, highlighter, boxes, underlines and bold (Iteration 3, M3)."""
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export.note_ir import upgrade
from recognition.ink_color import annotate_ink, positional_ink
from recognition.ink_palette import STANDARD, PagePalette, identity
from recognition.vlm_content import markdown_items
from reconstruction.document_layout import describe_items


class Page:
    def __init__(self, paper=(250, 248, 240), size=(400, 900)):
        self.rgb = np.full((*size, 3), paper, np.uint8)
        self.lines = []

    def write(self, text, x, baseline, color, thickness=2):
        size, descent = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, thickness)
        cv2.putText(self.rgb, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    tuple(bytes.fromhex(color)), thickness, cv2.LINE_AA)
        return {'text': text, 'bbox': [x, baseline - size[1] - 2, x + size[0], baseline + descent]}

    def line(self, *words):
        boxes = [w['bbox'] for w in words]
        line = {'text': ' '.join(w['text'] for w in words), 'words': list(words),
                'bbox': [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]}
        self.lines.append(line)
        return line

    def palette(self):
        palette = PagePalette(self.rgb, text_boxes=[line['bbox'] for line in self.lines])
        palette.find_marks()
        return palette


def page_with_pens(cast=(0, 0, 0)):
    page = Page()
    rows = [('Black words are most of the page', '1E1E1E'), ('more black writing here', '202020'),
            ('red pen note', 'C0392B'), ('blue pen note', '2E5FC0'), ('and black again', '1E1E1E')]
    for number, (text, color) in enumerate(rows):
        words, x = [], 20
        for word in text.split():
            words.append(page.write(word, x, 50 + 60 * number, color))
            x = words[-1]['bbox'][2] + 18
        page.line(*words)
    page.rgb = np.clip(page.rgb.astype(int) + np.array(cast), 0, 255).astype(np.uint8)
    return page


class PaletteTests(unittest.TestCase):
    def test_pens_are_found_and_words_snap_to_them(self):
        page = page_with_pens()
        palette = page.palette()
        self.assertEqual(len(palette.colors), 2)
        colors = {word['text']: palette.color(word['bbox']) for line in page.lines for word in line['words']}
        self.assertEqual(colors['Black'], '000000')
        self.assertEqual(colors['again'], '000000')
        red, blue = colors['red'], colors['blue']
        self.assertEqual(colors['note'], blue)               # last "note" is the blue one
        self.assertEqual(len({red, blue}), 2)
        r, g, b = bytes.fromhex(red)
        self.assertGreater(r, b)
        r, g, b = bytes.fromhex(blue)
        self.assertGreater(b, r)

    def test_pens_render_in_standard_colours_of_their_identity(self):
        palette = page_with_pens(cast=(-10, 0, 25)).palette()     # bluish whiteboard light
        self.assertEqual(sorted(palette.identities), ['blue', 'red'])
        self.assertEqual(sorted(palette.colors), sorted([STANDARD['blue'], STANDARD['red']]))
        self.assertEqual(identity('864F50'), 'red')                 # brownish photographed red marker
        self.assertEqual(identity('404250'), 'black')               # too grey to trust as a pen
        self.assertEqual(identity('3B7DDB'), 'blue')
        with patch.dict(os.environ, {'SNAP2NOTES_COLOR_MODE': 'source'}):
            source = page_with_pens().palette()
        self.assertFalse(set(source.colors) & set(STANDARD.values()))   # measured colours kept

    def test_colour_cast_and_ruling_do_not_make_black_ink_coloured(self):
        page = page_with_pens(cast=(-10, 0, 25))           # bluish whiteboard light
        for y in range(25, 400, 30):                        # printed blue ruling
            page.rgb[y:y + 2, :] = (170, 190, 230)
        palette = page.palette()
        self.assertEqual(palette.color(page.lines[0]['words'][0]['bbox']), '000000')
        self.assertEqual(palette.color(page.lines[1]['words'][1]['bbox']), '000000')
        self.assertNotEqual(palette.color(page.lines[2]['words'][0]['bbox']), '000000')

    def test_washed_out_navy_marker_is_reported_blue(self):
        # A dim photo of a navy whiteboard marker: grey stroke edges dominate, only the stroke
        # cores keep the dye.  The page's main ink is the blue pen, not black.
        def board(core):
            page = Page(paper=(170, 170, 166))
            for number, text in enumerate(['effective spot rate', 'pay K at time T', 'borrow at time zero',
                                           'arbitrage free', 'for sure possible']):
                words, x = [], 20
                for word in text.split():
                    words.append(page.write(word, x, 50 + 60 * number, '5A5A5A', thickness=7))
                    page.write(word, x, 50 + 60 * number, core, thickness=2)
                    x = words[-1]['bbox'][2] + 18
                page.line(*words)
            return page
        page = board('141A50')
        palette = page.palette()
        colors = {palette.color(word['bbox']) for line in page.lines for word in line['words']}
        self.assertEqual(len(colors), 1)
        r, g, b = bytes.fromhex(colors.pop())
        self.assertGreater(b, r + 40)
        page = board('161616')                               # the same with a black marker
        palette = page.palette()
        self.assertEqual({palette.color(word['bbox']) for line in page.lines for word in line['words']}, {'000000'})

    def test_any_colour_highlighter_and_black_writing_on_it(self):
        page = Page()
        page.rgb[20:70, 15:300] = (125, 240, 230)            # cyan marker
        page.rgb[100:150, 15:300] = (250, 160, 210)          # pink marker
        first = page.line(page.write('Lecture', 20, 58, '151515'), page.write('26', 170, 58, '151515'))
        second = page.line(page.write('pink', 20, 138, '151515'))
        page.line(page.write('plain', 20, 218, '151515'))
        palette = page.palette()
        cyan = palette.highlight(first['words'][0]['bbox'])
        pink = palette.highlight(second['words'][0]['bbox'])
        self.assertTrue(cyan and pink and cyan != pink)
        self.assertEqual(cyan, palette.highlight(first['words'][1]['bbox']))   # one marker, one code
        self.assertIsNone(palette.highlight(page.lines[2]['words'][0]['bbox']))
        self.assertEqual(palette.color(first['words'][0]['bbox']), '000000')
        self.assertEqual(palette.colors, [])

    def test_box_underline_and_rule_like_lines(self):
        page = Page()
        words = [page.write('framed', 40, 60, '151515'), page.write('formula', 160, 60, '151515')]
        cv2.rectangle(page.rgb, (30, 25), (290, 75), (192, 57, 43), 2)
        page.line(*words)
        under = page.write('no', 40, 160, '151515')
        cv2.line(page.rgb, (38, 170), (80, 170), (20, 20, 20), 2)
        rest = page.write('distinct', 100, 160, '151515')
        page.line(under, rest)
        long_line = page.write('separated', 40, 260, '151515')
        cv2.line(page.rgb, (0, 272), (899, 272), (20, 20, 20), 2)   # runs across the page
        page.line(long_line)
        palette = page.palette()
        self.assertEqual(len(palette.boxes), 1)
        self.assertNotEqual(palette.box_color(words[0]['bbox']), '000000')
        self.assertIsNone(palette.box_color(under['bbox']))
        others = [w['bbox'] for line in page.lines for w in line['words']]
        self.assertTrue(palette.underlined(under['bbox'], others))
        self.assertFalse(palette.underlined(rest['bbox'], others))
        self.assertFalse(palette.underlined(long_line['bbox'], others))
        self.assertFalse(palette.underlined(words[0]['bbox'], others))   # the frame's lower edge

    def test_bold_needs_thicker_strokes(self):
        page = Page()
        thin = [page.write(word, 20 + 130 * k, 60, '151515') for k, word in enumerate(['plain', 'words', 'here'])]
        page.line(*thin)
        heavy = page.write('Heavy', 20, 140, '151515', thickness=5)
        page.line(heavy)
        palette = page.palette()
        self.assertTrue(palette.bold(heavy['bbox']))
        self.assertFalse(palette.bold(thin[0]['bbox']))


class PositionalInkTests(unittest.TestCase):
    def test_words_are_coloured_where_written_even_if_ocr_misspells(self):
        page = Page()
        words = [page.write('Def', 20, 60, 'C0392B'), page.write('(Slice', 90, 60, 'C0392B'),
                 page.write('Rank)', 200, 60, 'C0392B'), page.write('For', 320, 60, '151515'),
                 page.write('all', 390, 60, '151515')]
        line = page.line(*words)
        # The OCR reads the words differently from the transcription.
        for word, read in zip(line['words'], ['Def', '(Slioe', 'Rauk)', 'For', 'al1']):
            word['text'] = read
        palette = page.palette()
        item = {'kind': 'paragraph', 'segments': [{'text': 'Def (Slice Rank) For all'}],
                'layout': {'bbox': line['bbox'], 'line_bbox': line['bbox']}}
        self.assertTrue(positional_ink(item, line['bbox'], page.lines, palette))
        segments = upgrade({'pages': [{'items': [item]}]})['pages'][0]['items'][0]['segments']
        red = [s for s in segments if s.get('style', {}).get('color')]
        self.assertEqual(len(red), 1)
        self.assertEqual(red[0]['text'], 'Def (Slice Rank)')     # the spaces between red words are red too
        self.assertEqual(segments[-1], {'text': ' For all'})

    def test_transcription_bold_is_kept_only_with_thick_strokes(self):
        page = Page()
        words = [page.write('Theorem', 20, 60, '151515', thickness=5), page.write('holds', 200, 60, '151515'),
                 page.write('always', 320, 60, '151515')]
        line = page.line(*words)
        other = page.line(page.write('plain', 20, 140, '151515'), page.write('text', 140, 140, '151515'))
        palette = page.palette()
        items = markdown_items('**Theorem** holds **always**')
        self.assertEqual([s.get('style') for s in items[0]['segments']], [{'bold': True}, None, {'bold': True}])
        item = items[0]
        item['layout'] = {'bbox': line['bbox'], 'line_bbox': line['bbox']}
        positional_ink(item, line['bbox'], page.lines, palette)
        self.assertEqual(item['segments'][0].get('style'), {'bold': True})
        self.assertNotIn('style', item['segments'][2])          # the model said bold; the pen did not

    def test_boxed_side_of_an_equation(self):
        page = Page()
        lhs = page.write('Fnds', 30, 60, '151515')
        rhs = page.write('=M-N', 140, 60, '151515')
        cv2.rectangle(page.rgb, (22, 25), (125, 75), (192, 57, 43), 2)
        page.line(lhs, rhs)
        palette = page.palette()
        items = [{'kind': 'math', 'latex': r'F n ds = M - N'}]
        region = {'id': 'r', 'source_bbox': [0, 0, 900, 100]}
        describe_items(items, region, [])
        items[0]['layout']['line_bbox'] = [22, 25, 260, 75]
        annotate_ink(items, page.rgb, region['source_bbox'], page.lines, palette)
        self.assertEqual(items[0]['latex'], r'\boxed{F n ds} = M - N')
        self.assertTrue(items[0]['style']['box']['part'])


if __name__ == '__main__':
    unittest.main()
