"""Word (.docx) export from the note IR.

Text, colour, highlight (any colour, as shading), bold/underline/strike and boxes are
written with python-docx.  Formulas become editable Word equations (OMML): every formula
of the document goes through **one** pandoc call, and the equations are taken back out of
pandoc's document in order.  Page layout follows the same ``plan_page`` as the PDF.
"""
from __future__ import annotations

import copy
import io
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Mm, Pt, RGBColor
from lxml import etree

if __package__ == "pipeline.export":
    from ..reconstruction.document_layout import plan_page
    from .note_ir import arrow_marks, segment_style, upgrade, with_arrow_glyphs
else:
    from reconstruction.document_layout import plan_page
    from export.note_ir import arrow_marks, segment_style, upgrade, with_arrow_glyphs

M_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
PAGE_WIDTH_MM, MARGIN_MM = 210, 22
TEXT_WIDTH_MM = PAGE_WIDTH_MM - 2 * MARGIN_MM
LONG_FORMULA = re.compile(r'\\begin\{(?:array|aligned|cases|[pbvBV]?matrix)')


# --------------------------------------------------------------------------- formulas

def formula_source(latex):
    """Single-line TeX for pandoc's ``$…$``; colour commands are carried by the IR instead."""
    latex = re.sub(r'\\(?:textcolor|color)\s*(?:\[[^\[\]]*\]\s*)?\{[^{}]*\}', '', latex)
    latex = re.sub(r'\\(?:label|tag)\{[^{}]*\}', '', latex)
    return ' '.join(latex.replace('$', r'\$').split())


def pandoc_command():
    try:
        import pypandoc
        return pypandoc.get_pandoc_path()
    except (ImportError, OSError):
        return shutil.which('pandoc')


def convert_formulas(formulas, pandoc=None):
    """Return one ``m:oMath`` element (or None) per formula, from a single pandoc run."""
    if not formulas:
        return []
    pandoc = pandoc or pandoc_command()
    if not pandoc:
        return [None] * len(formulas)
    lines = []
    for index, latex in enumerate(formulas):
        source = formula_source(latex)
        lines.append(f'F{index}Z ${source}$' if source else f'F{index}Z')
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / 'formulas.docx'
        result = subprocess.run([pandoc, '-f', 'markdown-auto_identifiers', '-t', 'docx', '-o', str(target)],
                                input='\n\n'.join(lines) + '\n', capture_output=True, text=True,
                                encoding='utf-8', timeout=120)
        if result.returncode or not target.exists():
            return [None] * len(formulas)
        xml = zipfile.ZipFile(target).read('word/document.xml')
    root = etree.fromstring(xml)
    found = {}
    for paragraph in root.iter(f'{{{W_NS}}}p'):
        text = ''.join(paragraph.itertext())
        match = re.match(r'F(\d+)Z', text)
        if not match:
            continue
        maths = list(paragraph.iter(f'{{{M_NS}}}oMath'))
        if len(maths) == 1:
            found[int(match.group(1))] = maths[0]
    return [found.get(index) for index in range(len(formulas))]


def math_run_properties(run, style):
    """Colour/shade one OMML run: ``m:r`` holds an optional ``w:rPr`` after ``m:rPr``."""
    if not style.get('color') and not style.get('highlight') and not style.get('bold'):
        return
    properties = run.find(f'{{{W_NS}}}rPr')
    if properties is None:
        properties = etree.Element(f'{{{W_NS}}}rPr')
        math_properties = run.find(f'{{{M_NS}}}rPr')
        run.insert(0 if math_properties is None else 1, properties)
    if style.get('bold'):
        etree.SubElement(properties, f'{{{W_NS}}}b')
    if style.get('color'):
        etree.SubElement(properties, f'{{{W_NS}}}color').set(f'{{{W_NS}}}val', style['color'])
    if style.get('highlight'):
        shade = etree.SubElement(properties, f'{{{W_NS}}}shd')
        shade.set(f'{{{W_NS}}}val', 'clear')
        shade.set(f'{{{W_NS}}}color', 'auto')
        shade.set(f'{{{W_NS}}}fill', style['highlight'])


def styled_math(math, style, row_colors=None):
    """A styled copy of an ``m:oMath``; aligned rows may carry their own colours."""
    math = copy.deepcopy(math)
    rows = list(math.iter(f'{{{M_NS}}}e'))
    arrays = [node for node in math.iter(f'{{{M_NS}}}eqArr')]
    if row_colors and len(arrays) == 1:
        rows = arrays[0].findall(f'{{{M_NS}}}e')
        if len(rows) == len(row_colors):
            for row, color in zip(rows, row_colors):
                for run in row.iter(f'{{{M_NS}}}r'):
                    math_run_properties(run, {**style, **({'color': color} if color else {})})
            return wrap_box(math, style)
    for run in math.iter(f'{{{M_NS}}}r'):
        math_run_properties(run, style)
    return wrap_box(math, style)


def wrap_box(math, style):
    if not style.get('box') or style['box'].get('part'):    # a part frame is \\boxed{} in the TeX
        return math
    box = etree.Element(f'{{{M_NS}}}borderBox')
    body = etree.SubElement(box, f'{{{M_NS}}}e')
    for child in list(math):
        body.append(child)
    math.append(box)
    return math


def to_docx_element(element):
    return parse_xml(etree.tostring(element))


# --------------------------------------------------------------------------- runs

def set_shading(properties, fill):
    shade = OxmlElement('w:shd')
    shade.set(qn('w:val'), 'clear')
    shade.set(qn('w:color'), 'auto')
    shade.set(qn('w:fill'), fill)
    properties.append(shade)


def border_element(tag, color, size=6, space=1):
    border = OxmlElement(tag)
    border.set(qn('w:val'), 'single')
    border.set(qn('w:sz'), str(size))
    border.set(qn('w:space'), str(space))
    border.set(qn('w:color'), color)
    return border


def insert_before(parent, element, successors):
    """Insert respecting OOXML child order: before the first existing successor element."""
    for child in parent:
        if child.tag in {qn(tag) for tag in successors}:
            child.addprevious(element)
            return
    parent.append(element)


def text_run(paragraph, text, style, size=None):
    run = paragraph.add_run(text)
    font = run.font
    if style.get('bold'):
        font.bold = True
    if style.get('underline'):
        font.underline = True
    if style.get('strike'):
        font.strike = True
    if style.get('color'):
        font.color.rgb = RGBColor.from_string(style['color'])
    if size:
        font.size = size
    properties = run._r.get_or_add_rPr()
    if style.get('box'):
        properties.append(border_element('w:bdr', style['box']['color'], 4, 0))
    if style.get('highlight'):
        set_shading(properties, style['highlight'])
    return run


class Writer:
    def __init__(self, content, out, formulas):
        self.content = content
        self.out = Path(out)
        self.formulas = formulas
        self.position = 0
        self.stats = {'formulas': 0, 'equations': 0, 'formula_fallbacks': 0, 'tables': 0, 'images': 0}
        self.document = Document()
        section = self.document.sections[0]
        section.page_width, section.page_height = Mm(PAGE_WIDTH_MM), Mm(297)
        for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
            setattr(section, side, Mm(MARGIN_MM))
        normal = self.document.styles['Normal']
        normal.font.name = 'Calibri'
        normal.font.size = Pt(11)
        normal.element.rPr.rFonts.set(qn('w:eastAsia'), 'PingFang SC')
        normal.paragraph_format.space_after = Pt(4)
        heading = self.document.styles['Heading 2']
        heading.font.color.rgb = RGBColor(0, 0, 0)
        heading.font.size = Pt(14)

    # Formulas are consumed in the order ``collect_formulas`` produced them.
    def next_math(self, latex, style, row_colors=None):
        self.stats['formulas'] += 1
        math = self.formulas[self.position] if self.position < len(self.formulas) else None
        self.position += 1
        if math is None:
            self.stats['formula_fallbacks'] += 1
            return None
        self.stats['equations'] += 1
        return to_docx_element(styled_math(math, style, row_colors))

    def inline_math(self, paragraph, latex, style):
        math = self.next_math(latex, style)
        if math is None:
            run = text_run(paragraph, latex, style)
            run.font.italic = True
            return
        paragraph._p.append(math)

    def display_math(self, container, latex, style, indent=0, centered=False, row_colors=None):
        paragraph = container.add_paragraph()
        self.place(paragraph, indent, centered)
        math = self.next_math(latex, style, row_colors)
        if math is None:
            run = text_run(paragraph, latex, style)
            run.font.italic = True
            return paragraph
        block = parse_xml(f'<m:oMathPara {nsdecls("m")}><m:oMathParaPr><m:jc m:val="{"center" if centered else "left"}"/>'
                          '</m:oMathParaPr></m:oMathPara>')
        block.append(math)
        paragraph._p.append(block)
        return paragraph

    @staticmethod
    def place(paragraph, indent, centered, width=TEXT_WIDTH_MM):
        if centered:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif indent >= .025:
            paragraph.paragraph_format.left_indent = Mm(indent * width)

    def segments(self, paragraph, segments, item, size=None):
        for segment in segments:
            style = segment_style(segment, item)
            if 'latex' in segment:
                self.inline_math(paragraph, segment['latex'], style)
            elif segment.get('text'):
                text_run(paragraph, segment['text'], style, size)

    # ----------------------------------------------------------------------- items
    def item(self, container, item, indent=0, centered=False, width_fraction=1, column_mm=TEXT_WIDTH_MM):
        kind = item['kind']
        style = item.get('style') or {}
        if style.get('box') and not style['box'].get('part') and kind in ('paragraph', 'math'):
            container = self.box_cell(container, style['box']['color'], indent, column_mm)
            indent, centered = 0, False
        if kind == 'heading':
            paragraph = container.add_paragraph(style='Heading 2')
            self.place(paragraph, indent, centered, column_mm)
            self.segments(paragraph, item['segments'], item)
        elif kind in ('paragraph', 'margin_note'):
            pending = []

            def flush():
                if pending:
                    paragraph = container.add_paragraph()
                    self.place(paragraph, indent, centered, column_mm)
                    self.segments(paragraph, pending, item, Pt(9) if kind == 'margin_note' else None)
                    pending.clear()
            for segment in item['segments']:
                latex = segment.get('latex', '')
                if latex and (len(latex) > 150 or LONG_FORMULA.search(latex)):
                    flush()
                    self.display_math(container, latex, segment_style(segment, item), indent, True)
                else:
                    pending.append(segment)
            flush()
        elif kind == 'math':
            self.display_math(container, item['latex'], {k: v for k, v in style.items() if k != 'box'},
                              indent, centered, item.get('row_colors'))
        elif kind == 'table':
            self.table(container, item, indent, column_mm)
        elif kind in ('figure', 'diagram'):
            path = item.get('path') or item.get('fallback_png')
            if path and (self.out / path).exists():
                paragraph = container.add_paragraph()
                self.place(paragraph, indent, centered, column_mm)
                usable = column_mm * (1 - indent)
                paragraph.add_run().add_picture(str(self.out / path), width=Mm(max(10, usable * min(1, width_fraction))))
                self.stats['images'] += 1
        elif kind == 'rule':
            paragraph = container.add_paragraph()
            properties = paragraph._p.get_or_add_pPr()
            borders = OxmlElement('w:pBdr')
            borders.append(border_element('w:bottom', style.get('color', '000000'), 6, 1))
            properties.append(borders)

    def box_cell(self, container, color, indent, column_mm):
        """A one-cell table with coloured borders: a framed formula or paragraph."""
        table = container.add_table(rows=1, cols=1)
        table.autofit = True
        properties = table._tbl.tblPr
        # Schema order inside w:tblPr: … tblInd, tblBorders, shd, tblLayout, tblCellMar, tblLook.
        later = ('w:shd', 'w:tblLayout', 'w:tblCellMar', 'w:tblLook')
        if indent >= .025:
            indentation = OxmlElement('w:tblInd')
            indentation.set(qn('w:w'), str(int(Mm(indent * column_mm).twips)))
            indentation.set(qn('w:type'), 'dxa')
            insert_before(properties, indentation, ('w:tblBorders',) + later)
        borders = OxmlElement('w:tblBorders')
        for side in ('top', 'left', 'bottom', 'right'):
            borders.append(border_element('w:' + side, color, 6, 0))
        insert_before(properties, borders, later)
        cell = table.cell(0, 0)
        cell._tc.remove(cell.paragraphs[0]._p)
        return cell

    def table(self, container, item, indent, column_mm):
        rows = item['rows']
        columns = max((len(row) for row in rows), default=1)
        table = container.add_table(rows=len(rows), cols=columns)
        table.style = self.document.styles['Table Grid']
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        self.stats['tables'] += 1
        for r, row in enumerate(rows):
            for c in range(columns):
                cell = table.cell(r, c)
                paragraph = cell.paragraphs[0]
                if c < len(row):
                    bold = r == 0 and item.get('header') is not False
                    self.segments(paragraph, row[c], {**item, 'style': {**(item.get('style') or {}), **({'bold': True} if bold else {})}})

    # ----------------------------------------------------------------------- pages
    def page(self, page, column_mode):
        items = page_items(page)
        if not (page.get('source_size') and all('layout' in item for item in items)):
            for item in items:
                self.item(self.document, item)
            return
        plan = plan_page(items, page['source_size'], column_mode)
        for band in plan:
            columns = band['columns']
            if band['mode'] != 'side':
                for column in columns:
                    self.column(self.document, items, column, TEXT_WIDTH_MM)
                continue
            total = sum(column['box'][2] - column['box'][0] for column in columns)
            table = self.document.add_table(rows=1, cols=len(columns))
            table.autofit = False
            for cell, column in zip(table.rows[0].cells, columns):
                width = TEXT_WIDTH_MM * (column['box'][2] - column['box'][0]) / total
                cell.width = Mm(width)
                cell._tc.remove(cell.paragraphs[0]._p)
                self.column(cell, items, column, width)
                if not cell.paragraphs and not cell.tables:
                    cell.add_paragraph()
                if cell._tc[-1].tag == qn('w:tbl'):
                    cell.add_paragraph()

    def column(self, container, items, column, column_mm):
        box = column['box']
        width = max(1, box[2] - box[0])
        for entry in column['entries']:
            item = items[entry['index']]
            layout_box = item['layout'].get('line_bbox', item['layout']['bbox'])
            fraction = min(1, (layout_box[2] - layout_box[0]) / max(1, width * (1 - entry['indent'])))
            self.item(container, item, entry['indent'], entry['centered'], fraction, column_mm)

    def build(self):
        for number, page in enumerate(self.content['pages']):
            if number:
                self.document.add_page_break()
            self.page(page, self.content.get('column_mode', 'stacked'))
        return self.document


def page_items(page):
    """Items with annotation-arrow glyphs (Word shows arrows inline)."""
    marks = arrow_marks(page)
    return [with_arrow_glyphs(item, marks.get(index, ([], []))) for index, item in enumerate(page['items'])]


def collect_formulas(content):
    """Every formula in the order ``Writer`` will meet it (page plan order)."""
    found = []

    def segments(segment_list):
        found.extend(segment['latex'] for segment in segment_list if 'latex' in segment)

    def item(value):
        kind = value['kind']
        if kind in ('heading', 'paragraph', 'margin_note'):
            segments(value['segments'])
        elif kind == 'math':
            found.append(value['latex'])
        elif kind == 'table':
            for row in value['rows']:
                for cell in row:
                    segments(cell)

    for page in content['pages']:
        items = page_items(page)
        if page.get('source_size') and all('layout' in value for value in items):
            plan = plan_page(items, page['source_size'], content.get('column_mode', 'stacked'))
            for band in plan:
                for column in band['columns']:
                    for entry in column['entries']:
                        item(items[entry['index']])
        else:
            for value in items:
                item(value)
    return found


def make_docx(content, out, target=None, pandoc=None):
    """Write ``notes.docx`` next to the figures it embeds; returns export statistics."""
    content = upgrade(content)
    out = Path(out)
    writer = Writer(content, out, convert_formulas(collect_formulas(content), pandoc))
    document = writer.build()
    buffer = io.BytesIO()
    document.save(buffer)
    target = Path(target) if target else out / 'notes.docx'
    target.write_bytes(buffer.getvalue())
    return writer.stats


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description='Write notes.docx from a run directory\'s content.json.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    content = json.loads((args.output / 'content.json').read_text(encoding='utf-8'))
    print(json.dumps(make_docx(content, args.output)))


if __name__ == '__main__':
    main()
