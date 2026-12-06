import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export.latex_content import make_tex
from export.markdown_content import make_markdown
from recognition.ink_color import annotate_ink
from recognition.vlm_content import markdown_items
from reconstruction.document_layout import describe_items


class InkColorTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((150, 430, 3), (249, 246, 228), dtype=np.uint8)
        self.rgb[::20] = (218, 213, 196)  # notebook rules

    def write(self, text, x, baseline, color):
        size, descent = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .8, 2)
        cv2.putText(self.rgb, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    .8, tuple(bytes.fromhex(color)), 2, cv2.LINE_AA)
        return {'text': text, 'bbox': [x, baseline - size[1], x + size[0], baseline + descent]}

    def recognize_colors(self, markdown, lines=()):
        items = markdown_items(markdown)
        region = {'id': 'test', 'source_bbox': [0, 0, 430, 150]}
        describe_items(items, region, lines)
        annotate_ink(items, self.rgb, region['source_bbox'], lines)
        return {'pages': [{'items': items}]}

    def test_colored_equations_and_black_heading_without_ocr_boxes(self):
        self.write('x=2', 10, 33, '005589')
        self.write('x=3', 10, 75, 'B93391')
        self.write('Next', 10, 119, '100D0F')
        content = self.recognize_colors('$$x=2$$\n$$x=3$$\n# Next')
        first, second, heading = content['pages'][0]['items']
        self.assertEqual(first['ink_color'], '005589')
        self.assertEqual(second['ink_color'], 'B93391')
        self.assertNotIn('ink_color', heading['segments'][0])
        tex = make_tex(content)
        self.assertIn(r'{\color[HTML]{005589}$\displaystyle x=2$}', tex)
        self.assertIn(r'{\color[HTML]{B93391}$\displaystyle x=3$}', tex)
        # Markdown carries ink as inline HTML (IR v3); the heading stays plain.
        self.assertEqual(make_markdown(content),
                         '<div style="color:#005589">\n\n$$\nx=2\n$$\n\n</div>\n\n'
                         '<div style="color:#B93391">\n\n$$\nx=3\n$$\n\n</div>\n\n# Next\n')

    def test_red_annotation_next_to_black_text_preserves_word_boundaries(self):
        base = self.write('Series', 8, 47, '000000')
        note = self.write('converges', 112, 47, 'DC151A')
        line = {'text': 'Series converges', 'words': [base, note], 'bbox': [6, 25, 270, 60]}
        content = self.recognize_colors('Series converges', [line])
        self.assertIn(r'Series {\color[HTML]{DC151A}converges}', make_tex(content))
        self.assertEqual(make_markdown(content), 'Series <span style="color:#DC151A">converges</span>\n')

    def test_one_display_can_contain_rows_in_different_inks(self):
        self.write('x=1', 10, 33, '005589')
        self.write('x=2', 10, 76, 'B93391')
        self.write('x=3', 10, 119, '000000')
        latex = r'\begin{aligned}x&=1\\x&=2\\x&=3\end{aligned}'
        content = self.recognize_colors('$$' + latex + '$$')
        display = content['pages'][0]['items'][0]
        self.assertEqual(display['ink_row_colors'], ['005589', 'B93391', '000000'])
        self.assertIn(r'\color[HTML]{B93391}x&\color[HTML]{B93391}=2', make_tex(content))
        self.assertEqual(make_markdown(content), '$$\n' + latex + '\n$$\n')

    def test_highlight_behind_black_writing_is_not_the_pen_color(self):
        self.rgb[14:52, 8:110] = (248, 247, 135)
        line = self.write('Series', 15, 42, '111111')
        content = self.recognize_colors('Series', [line])
        segment = content['pages'][0]['items'][0]['segments'][0]
        self.assertNotIn('ink_color', segment)
        self.assertTrue(segment['highlight'])
        self.assertIn(r'\colorbox[HTML]{FFF47A}{\strut Series}', make_tex(content))

    def test_table_inline_math_and_adjacent_alignment_cells(self):
        lines = [self.write('rate', 8, 32, '000000'), self.write('x', 130, 32, 'E02018'),
                 self.write('x=1', 10, 75, '005589'), self.write('x=2', 10, 119, 'B93391')]
        for line in lines[2:]:
            line['words'] = [{'text': '=', 'bbox': [35, line['bbox'][1], 48, line['bbox'][3]]}]
        content = self.recognize_colors('| rate | $x$ |\n| --- | --- |\n$$x=1$$\n$$x=2$$', lines)
        content['pages'][0]['source_size'] = [430, 150]
        tex = make_tex(content)
        self.assertIn(r'{\color[HTML]{E02018}\(x\)}', tex)
        self.assertIn(r'\color[HTML]{005589}x&\color[HTML]{005589}=1', tex)
        self.assertIn(r'\color[HTML]{B93391}x&\color[HTML]{B93391}=2', tex)
        markdown = make_markdown(content)
        self.assertIn('| rate | <span style="color:#E02018">$x$</span> |', markdown)
        self.assertIn('<div style="color:#005589">', markdown)
