"""IR v3 upgrade and the Word export."""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from export.docx_content import collect_formulas, make_docx
from export.latex_content import make_tex
from export.markdown_content import make_markdown
from export.note_ir import SCHEMA, upgrade
from export.tex_support import check_tex_environment

ROOT = Path(__file__).resolve().parents[1]


def layout(region, bbox, region_box=None, **extra):
    return {'layout': {'region': region, 'bbox': region_box or bbox, 'line_bbox': bbox, **extra}}


STYLED = {'schema': SCHEMA, 'pages': [{'items': [
    {'kind': 'heading', 'segments': [{'text': 'Slice rank'}]},
    {'kind': 'paragraph', 'segments': [
        {'text': 'Def ', 'style': {'color': 'C0392B', 'underline': True}},
        {'text': 'important', 'style': {'highlight': '7FE3F0', 'bold': True}},
        {'text': ' and '},
        {'latex': r'\frac{a}{b}', 'style': {'color': '2E6FD0'}},
        {'text': ' boxed', 'style': {'box': {'color': '2E8B57'}}},
        {'text': ' gone', 'style': {'strike': True}}]},
    {'kind': 'math', 'latex': r'\begin{aligned}x&=1\\y&=2\end{aligned}', 'row_colors': ['C0392B', None]},
    {'kind': 'math', 'latex': 'E=mc^2', 'style': {'box': {'color': 'C0392B'}}},
    {'kind': 'table', 'header': True, 'rows': [[[{'text': 'n'}], [{'text': 'cost'}]],
                                              [[{'latex': 'k'}], [{'latex': '2^k', 'style': {'color': 'C0392B'}}]]]},
    {'kind': 'rule', 'style': {'color': '2E6FD0'}},
    {'kind': 'figure', 'path': 'figures/p1.png', 'width_fraction': .5},
]}]}


class NoteIRTests(unittest.TestCase):
    def test_legacy_ink_runs_become_styled_segments(self):
        legacy = {'pages': [{'items': [
            {'kind': 'paragraph', 'segments': [{'text': 'Series converges fast', 'highlight': True,
                                                'ink_runs': [{'start': 7, 'end': 16, 'color': 'DC151A'}]}]},
            {'kind': 'math', 'latex': 'x', 'ink_color': '005589', 'ink_row_colors': ['005589']},
        ]}]}
        content = upgrade(legacy)
        self.assertEqual(content['schema'], SCHEMA)
        paragraph, math = content['pages'][0]['items']
        self.assertEqual(paragraph['segments'], [
            {'text': 'Series ', 'style': {'highlight': 'FFF47A'}},
            {'text': 'converges', 'style': {'color': 'DC151A', 'highlight': 'FFF47A'}},
            {'text': ' fast', 'style': {'highlight': 'FFF47A'}}])
        self.assertEqual(math['style'], {'color': '005589'})
        self.assertEqual(math['row_colors'], ['005589'])
        self.assertNotIn('ink_color', math)
        # The original is untouched and v3 input passes through.
        self.assertIn('ink_runs', legacy['pages'][0]['items'][0]['segments'][0])
        self.assertIs(upgrade(content), content)

    def test_black_is_the_default_and_is_not_stored(self):
        content = upgrade({'pages': [{'items': [{'kind': 'paragraph', 'segments': [{'text': 'a', 'ink_color': '000000'}]}]}]})
        self.assertEqual(content['pages'][0]['items'][0]['segments'], [{'text': 'a'}])


class LatexStyleTests(unittest.TestCase):
    def test_every_style_reaches_the_tex(self):
        tex = make_tex(STYLED)
        self.assertIn(r'\uline{Def }', tex)
        self.assertIn(r'\colorbox[HTML]{7FE3F0}{\strut \textbf{important}}', tex)
        self.assertIn(r'{\color[HTML]{2E6FD0}\(\frac{a}{b}\)}', tex)
        self.assertIn(r'\fcolorbox[HTML]{2E8B57}{FFFFFF}{\strut  boxed}', tex)
        self.assertIn(r'\sout{ gone}', tex)
        self.assertIn(r'\fcolorbox[HTML]{C0392B}{FFFFFF}{\strut $\displaystyle E=mc^2$}', tex)
        self.assertIn(r'\color[HTML]{C0392B}x&\color[HTML]{C0392B}=1', tex)
        self.assertIn(r'\color[HTML]{2E6FD0}\rule', tex)

    def test_styled_note_compiles(self):
        try:
            engine = check_tex_environment()
        except RuntimeError:
            self.skipTest('TeX not installed')
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'figures').mkdir()
            Image.new('RGB', (40, 20), 'white').save(Path(folder) / 'figures' / 'p1.png')
            (Path(folder) / 'content.tex').write_text(make_tex(STYLED), encoding='utf-8')
            result = subprocess.run([engine, '-interaction=nonstopmode', '-halt-on-error', 'content.tex'],
                                    cwd=folder, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_markdown_styles_are_inline_html(self):
        markdown = make_markdown(STYLED)
        self.assertIn('<span style="color:#C0392B;text-decoration:underline">Def</span> ', markdown)
        self.assertIn('<span style="background-color:#7FE3F0">**important**</span>', markdown)
        self.assertIn('border:1px solid #2E8B57', markdown)


class DocxTests(unittest.TestCase):
    def export(self, content):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        (out / 'figures').mkdir()
        Image.new('RGB', (40, 20), 'white').save(out / 'figures' / 'p1.png')
        stats = make_docx(content, out)
        with ZipFile(out / 'notes.docx') as archive:
            return stats, archive.read('word/document.xml').decode(), archive.namelist()

    def test_formulas_are_editable_equations_with_styles(self):
        stats, xml, names = self.export(STYLED)
        self.assertEqual(stats['formulas'], len(collect_formulas(STYLED)))
        self.assertEqual(stats['formula_fallbacks'], 0)
        self.assertEqual(len(re.findall(r'<m:oMath[ >]', xml)), stats['formulas'])
        self.assertEqual(stats['tables'], 1)
        self.assertEqual(stats['images'], 1)
        self.assertTrue(any(name.startswith('word/media/') for name in names))
        self.assertIn('<w:shd w:val="clear" w:color="auto" w:fill="7FE3F0"/>', xml)      # any highlight colour
        self.assertIn('<w:bdr w:val="single" w:sz="4" w:space="0" w:color="2E8B57"/>', xml)  # boxed words
        self.assertIn('<w:strike/>', xml)
        self.assertIn('<w:u w:val="single"/>', xml)
        self.assertIn('<w:bottom w:val="single" w:sz="6" w:space="1" w:color="2E6FD0"/>', xml)  # rule
        # Coloured formula runs, row colours in the aligned display and a framed equation.
        self.assertRegex(xml, r'<m:r>(?:<m:rPr>.*?</m:rPr>)?<w:rPr><w:color w:val="2E6FD0"/></w:rPr><m:t>a</m:t>')
        self.assertIn('<m:eqArr>', xml)
        self.assertIn('<w:color w:val="C0392B"/></w:rPr><m:t>x</m:t>', xml)
        self.assertIn('<w:top w:val="single" w:sz="6" w:space="0" w:color="C0392B"/>', xml)

    def test_formula_pandoc_cannot_read_falls_back_to_text(self):
        content = {'pages': [{'items': [{'kind': 'math', 'latex': r'\begin{weird}x'}, {'kind': 'math', 'latex': 'y'}]}]}
        stats, xml, _ = self.export(content)
        self.assertEqual((stats['equations'], stats['formula_fallbacks']), (1, 1))
        self.assertIn(r'\begin{weird}x', xml)

    def test_page_columns_side_by_side_become_a_table(self):
        items = [
            {'kind': 'paragraph', 'segments': [{'text': 'left one'}], **layout('a', [0, 0, 400, 50], [0, 0, 400, 350], role='column')},
            {'kind': 'paragraph', 'segments': [{'text': 'left two'}], **layout('a', [0, 300, 400, 350], [0, 0, 400, 350], role='column')},
            {'kind': 'paragraph', 'segments': [{'text': 'right one'}], **layout('b', [600, 0, 1000, 50], [600, 0, 1000, 350], role='column')},
            {'kind': 'paragraph', 'segments': [{'text': 'right two'}], **layout('b', [600, 300, 1000, 350], [600, 0, 1000, 350], role='column')}]
        page = {'items': items, 'source_size': [1000, 400]}
        _, stacked, _ = self.export({'pages': [page]})
        self.assertNotIn('<w:tbl>', stacked)
        order = [stacked.index(text) for text in ('left one', 'left two', 'right one', 'right two')]
        self.assertEqual(order, sorted(order))
        _, side, _ = self.export({'pages': [page], 'column_mode': 'side-by-side'})
        self.assertEqual(side.count('<w:tc>'), 2)

    def test_real_run_exports(self):
        run = ROOT.parent / 'data' / 'iter3_runs' / 'm1' / 'dev'
        if not (run / 'content.json').exists():
            self.skipTest('evaluation run not present')
        with tempfile.TemporaryDirectory() as folder:
            stats = make_docx(json.loads((run / 'content.json').read_text(encoding='utf-8')), run, Path(folder) / 'n.docx')
        self.assertEqual(stats['formula_fallbacks'], 0)
        self.assertGreater(stats['equations'], 50)


if __name__ == '__main__':
    unittest.main()
