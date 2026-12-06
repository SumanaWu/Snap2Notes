from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reconstruction.document_layout import describe_items, layout_bands
from export.latex_content import make_tex
from recognition.vlm_content import markdown_items, recognition_regions


class SourceLayoutTests(unittest.TestCase):
    def test_header_columns_indent_and_aligned_native_equations(self):
        items = []
        for name, box, markdown, lines in [
            ('heading', [30, 20, 970, 60], '# Notes', []),
            ('left', [50, 100, 475, 450], 'Starting paragraph\nIndented explanation\n$$x+2=9$$\n$$x=7$$', [
                {'bbox': [50, 104, 425, 128], 'text': 'Starting paragraph'},
                {'bbox': [98, 150, 425, 176], 'text': 'Indented explanation'},
                {'bbox': [108, 190, 280, 220], 'text': 'x+2=9',
                 'words': [{'bbox': [198, 190, 212, 220], 'text': '='}]},
                {'bbox': [152, 230, 280, 252], 'text': 'x=7',
                 'words': [{'bbox': [201, 230, 215, 252], 'text': '='}]},
            ]),
            ('right', [555, 105, 900, 360], 'Diagram', []),
        ]:
            parsed = markdown_items(markdown)
            if name == 'right':
                parsed = [{'kind': 'figure', 'path': 'figures/chart.png'}]
            describe_items(parsed, {'id': name, 'source_bbox': box}, lines)
            items.extend(parsed)
        bands = layout_bands(items, 1000)
        self.assertEqual([[indices for _, indices in band] for band in bands], [[[0]], [[1, 2, 3, 4], [5]]])
        source = make_tex({'pages': [{'items': items, 'source_size': [1000, 1500]}]})
        self.assertIn(r'\hspace*{0.1129\linewidth}', source)
        self.assertIn(r'x+2&=9', source)
        self.assertIn(r'x&=7', source)
        self.assertIn(r'\begin{aligned}', source)
        self.assertLess(source.index(r'\end{aligned}'), source.index('figures/chart.png'))

    def test_two_column_recognition_keeps_existing_figure(self):
        page = {'rectified_size': [1000, 900], 'ocr_lines': [],
                'blocks': [{'type': 'figure', 'bbox': [560, 560, 875, 750]}]}
        raw = [{'label': 'text', 'score': .8, 'coordinate': box}
               for box in ([50, 90, 460, 700], [530, 90, 950, 520])]
        regions = recognition_regions(page, raw)
        self.assertEqual([r['role'] for r in regions], ['column', 'column', 'figure'])
