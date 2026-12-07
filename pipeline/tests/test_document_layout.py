from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reconstruction.document_layout import describe_items, layout_bands, paired_table_rows
from export.latex_content import make_tex
from recognition.vlm_content import markdown_items, recognition_regions


class SourceLayoutTests(unittest.TestCase):
    def test_table_regions_keep_a_narrow_slide_gutter(self):
        items = []
        for name, kind, box in [
            ('title', 'heading', [120, 30, 840, 80]),
            ('first', 'paragraph', [130, 120, 485, 240]),
            ('second', 'paragraph', [130, 295, 450, 390]),
            ('label', 'heading', [492, 113, 605, 145]),
            ('grid', 'table', [491, 150, 850, 520]),
        ]:
            item = {'kind': kind}
            describe_items([item], {'id': name, 'source_bbox': box}, [])
            items.append(item)
        self.assertEqual([[indices for _, indices in band] for band in layout_bands(items, 1000)],
                         [[[0]], [[1, 2], [3, 4]]])

    def test_board_halves_read_column_by_column_below_a_title_row(self):
        # Two halves of a whiteboard (G | D) under a title written across both; the crops
        # touch at the gutter, and each "n)" label sits left of its equation, slightly lower.
        items = []
        for name, kind, box in [
            ('title', 'paragraph', [240, 260, 1540, 350]),
            ('g1', 'math', [380, 500, 850, 700]), ('d1', 'math', [886, 490, 1630, 710]),
            ('g2label', 'paragraph', [232, 760, 380, 850]), ('g2', 'math', [383, 750, 887, 950]),
            ('d2', 'math', [1030, 745, 1570, 970]),
            ('g3', 'math', [420, 980, 800, 1070]), ('d3', 'math', [1030, 985, 1400, 1075]),
        ]:
            item = {'kind': kind, 'latex': 'x'} if kind == 'math' else {'kind': kind}
            describe_items([item], {'id': name, 'source_bbox': box}, [])
            items.append(item)
        bands = [[indices for _, indices in band] for band in layout_bands(items, 1883)]
        self.assertEqual(bands, [[[0]], [[1, 3, 4, 6], [2, 5, 7]]])

    def test_flattened_table_uses_ocr_for_boundaries_and_preserves_transcription(self):
        items = markdown_items('SOC Code 13-2011\nArea Selected New York County')
        region = {'source_bbox': [0, 0, 500, 80]}
        lines = [{'text': text, 'bbox': box} for text, box in [
            ('SOCCode', [0, 1, 80, 20]), ('13-2011', [420, 2, 490, 20]),
            ('Area Selected', [0, 30, 100, 50]), ('NewYorkCnty', [350, 33, 490, 53]),
        ]]
        self.assertEqual(paired_table_rows(items, region, lines),
                         [['SOC Code', '13-2011'], ['Area Selected', 'New York County']])
        self.assertEqual(paired_table_rows(items, region, lines[:-1]), [])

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


class Iteration3LayoutTests(unittest.TestCase):
    def item(self, kind, region, box, line=None, role=None, text='x'):
        item = {'kind': kind, 'layout': {'region': region, 'bbox': box}}
        if kind == 'math':
            item['latex'] = text
        elif kind not in ('figure', 'rule'):
            item['segments'] = [{'text': text}]
        if line:
            item['layout']['line_bbox'] = line
        if role:
            item['layout']['role'] = role
        return item

    def test_page_columns_are_never_joined_without_measured_lines(self):
        from reconstruction.document_layout import join_source_rows
        left = self.item('paragraph', 'L', [52, 227, 707, 886], role='column', text='then sr(T)=|A|.')
        right = self.item('paragraph', 'R', [718, 231, 1194, 779], role='column', text='Define a tensor on')
        self.assertEqual(len(join_source_rows([left, right], 1206)), 2)
        a = self.item('paragraph', 'A', [0, 0, 300, 40], line=[0, 0, 300, 40], text='x = ')
        b = self.item('math', 'B', [305, 0, 400, 40], line=[305, 0, 400, 40], text='y')
        self.assertEqual(len(join_source_rows([a, b], 1000)), 1)

    def test_transcription_split_at_source_line_breaks(self):
        from reconstruction.document_layout import split_source_rows
        items = markdown_items(r'How wide is each page table entry ? $\Rightarrow 4$ How many entries in the page table ? $\Rightarrow 2^{7}$')
        region = {'id': 'r', 'source_bbox': [15, 792, 827, 908]}
        lines = [{'text': 'How wide is each page fable evitry', 'bbox': [22, 794, 615, 856]},
                 {'text': '27', 'bbox': [684, 801, 751, 852]}, {'text': '7', 'bbox': [611, 835, 653, 883]},
                 {'text': 'How many entries in the page table', 'bbox': [18, 845, 604, 910]},
                 {'text': '2', 'bbox': [772, 864, 805, 897]}]
        describe_items(items, region, lines)
        result = split_source_rows(items, region, lines)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['segments'][0]['text'], 'How wide is each page table entry ? ')
        self.assertTrue(result[1]['segments'][0]['text'].startswith('How many'))
        self.assertLess(result[0]['layout']['line_bbox'][1], result[1]['layout']['line_bbox'][1])

    def test_two_page_columns_are_stacked_from_the_margin(self):
        from reconstruction.document_layout import plan_page
        items = [self.item('paragraph', 'L', [52, 227, 600, 886], line=[60, 240, 590, 280], role='column', text='left'),
                 self.item('paragraph', 'R', [618, 231, 1194, 779], line=[720, 250, 1180, 290], role='column', text='right')]
        plan = plan_page(items, [1206, 918])
        self.assertEqual(plan[0]['mode'], 'stack')
        self.assertEqual([e['indent'] for c in plan[0]['columns'] for e in c['entries']][1], .1771)
        items[1]['layout']['line_bbox'] = [620, 250, 1180, 290]
        self.assertLess(plan_page(items, [1206, 918])[0]['columns'][1]['entries'][0]['indent'], .01)
        self.assertEqual(plan_page(items, [1206, 918], 'side-by-side')[0]['mode'], 'side')
        source = make_tex({'pages': [{'items': items, 'source_size': [1206, 918]}]})
        self.assertNotIn('max totalsize', source)

    def test_text_beside_a_figure_is_not_indented_or_centred(self):
        from reconstruction.document_layout import plan_page
        items = [self.item('paragraph', 'p', [0, 900, 930, 1230], line=[0, 946, 729, 1024], text='17 bit VA'),
                 self.item('figure', 'f', [97, 1000, 280, 1175]),
                 self.item('heading', 'p', [0, 900, 930, 1230], line=[324, 1035, 918, 1101], text='How many entries?'),
                 self.item('paragraph', 'p', [0, 900, 930, 1230], line=[294, 1152, 836, 1224], text='How wide? 5')]
        entries = {e['index']: e for band in plan_page(items, [936, 1254]) for c in band['columns'] for e in c['entries']}
        self.assertLess(entries[2]['indent'], .06)
        self.assertFalse(entries[2]['centered'])
        self.assertLess(entries[3]['indent'], .03)
        order = [e['index'] for band in plan_page(items, [936, 1254]) for c in band['columns'] for e in c['entries']]
        self.assertEqual(order, [0, 1, 2, 3])


class RuleTests(unittest.TestCase):
    def test_separator_between_text_rows_but_not_notebook_ruling(self):
        import numpy as np
        import cv2
        from recognition.marks import detect_rules
        page = np.full((400, 600, 3), 235, np.uint8)
        for y in range(40, 400, 30):
            cv2.line(page, (0, y), (599, y), (205, 215, 230), 1)  # printed ruling
        text = [[40, 60, 400, 90], [40, 220, 420, 250]]
        for box in text:
            cv2.putText(page, 'Def Slice Rank', (box[0], box[3] - 6), cv2.FONT_HERSHEY_SIMPLEX, .9, (20, 20, 20), 2)
        cv2.line(page, (35, 152), (480, 158), (30, 30, 30), 3)
        rules = detect_rules(page, [20, 30, 560, 300], text)
        self.assertEqual(len(rules), 1)
        self.assertAlmostEqual(rules[0]['y'], 155, delta=4)


class FigureLabelTests(unittest.TestCase):
    def test_short_label_text_becomes_one_caption_line(self):
        from recognition.vlm_content import figure_labels
        ocr = [{'text': 'ABalrog', 'bbox': [10, 10, 60, 30]}, {'text': 'whobespace', 'bbox': [10, 40, 80, 60]}]
        self.assertEqual(figure_labels('A Balrog\n\nwhole space', None, [0, 0, 100, 100], ocr), ['A Balrog', 'whole space'])

    def test_descriptions_tables_and_unrelated_readings_are_rejected(self):
        from recognition.vlm_content import figure_labels
        ocr = [{'text': 'river', 'bbox': [10, 10, 60, 30]}]
        self.assertIsNone(figure_labels('| a | b |\n|---|---|', None, [0, 0, 100, 100], []))
        self.assertIsNone(figure_labels('x' * 200, None, [0, 0, 100, 100], []))
        self.assertIsNone(figure_labels('Qq Zz', None, [0, 0, 100, 100], ocr))
