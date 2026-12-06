"""Note IR v3: the one structure behind the LaTeX, Word and Markdown exports.

A page holds ``items`` in source order.  Text lives in ``segments``; each segment is
either ``{"text": ...}`` or ``{"latex": ...}`` and may carry a ``style``::

    {"color": "C0392B", "highlight": "7FE3F0", "bold": true, "underline": true,
     "strike": true, "box": {"color": "C0392B"}}

Segments are concatenated as they are; spacing belongs to the text.  Items may also
carry an item-level ``style`` (for example a box around a displayed formula).  Item
kinds: heading, paragraph, math, table, figure, diagram, rule, annotation_arrow,
margin_note.

A page may carry ``annotations``: ``annotation_arrow`` entries ``{"from": i, "to": j,
"from_side", "to_side", "glyph", "shape", "bend", "style": {"color"}, "layout"}`` linking
two items by index.  The PDF draws them; Word and Markdown show the arrow glyph after the
``from`` item and before the ``to`` item.  An arrow inside one paragraph (``inline``) is
already a glyph segment of that paragraph.

Iteration-2 caches stored colour as ``ink_color``/``ink_runs``/``highlight``.
``upgrade`` converts them, so ``--render-only`` and ``--compile-only`` keep working.
"""
from __future__ import annotations

import copy
import re

SCHEMA = 'note-ir-3'
DEFAULT_HIGHLIGHT = 'FFF47A'
STYLE_KEYS = ('color', 'highlight', 'bold', 'underline', 'strike', 'box')
HEX = re.compile(r'#?([0-9A-Fa-f]{6})')


def hex_color(value):
    if isinstance(value, str):
        match = HEX.fullmatch(value.strip())
        if match:
            return match.group(1).upper()
    return None


def clean_style(style):
    """Drop empty values and normalise colours; black text colour is the default and is omitted."""
    result = {}
    for key in STYLE_KEYS:
        value = (style or {}).get(key)
        if key in ('color',):
            value = hex_color(value)
            if value and value != '000000':
                result[key] = value
        elif key == 'highlight':
            if value and not isinstance(value, str):    # True (also numpy's) from older caches
                value = DEFAULT_HIGHLIGHT
            value = hex_color(value)
            if value:
                result[key] = value
        elif key == 'box':
            if value and not isinstance(value, (str, dict)):
                value = {'color': '000000'}
            if isinstance(value, dict):
                result[key] = {'color': hex_color(value.get('color')) or '000000'}
                if value.get('part'):
                    result[key]['part'] = True     # only the \\boxed{…} part of the formula is framed
            elif hex_color(value):
                result[key] = {'color': hex_color(value)}
        elif value:
            result[key] = True
    return result


def legacy_style(value):
    style = dict(value.get('style') or {})
    if 'color' not in style and value.get('ink_color'):
        style['color'] = value['ink_color']
    if 'highlight' not in style and value.get('highlight'):
        style['highlight'] = value['highlight']
    return clean_style(style)


def upgrade_segment(segment):
    """Split a legacy text segment at its ink runs; each piece gets its own style."""
    base = legacy_style(segment)
    extra = {k: v for k, v in segment.items() if k not in ('text', 'latex', 'ink_color', 'ink_runs', 'highlight', 'style')}
    if 'latex' in segment:
        return [{'latex': segment['latex'], **extra, **({'style': base} if base else {})}]
    literal = segment.get('text', '')
    runs = sorted(segment.get('ink_runs') or [], key=lambda run: run['start'])
    pieces = []
    offset = 0

    def add(text, style):
        if not text:
            return
        style = clean_style(style)
        if pieces and pieces[-1].get('style', {}) == style and 'text' in pieces[-1]:
            pieces[-1]['text'] += text
            return
        pieces.append({'text': text, **extra, **({'style': style} if style else {})})

    for run in runs:
        start, end = max(offset, run['start']), max(offset, run['end'])
        add(literal[offset:start], base)
        style = dict(base)
        if run.get('color'):
            style['color'] = run['color']
        if run.get('highlight'):
            style['highlight'] = run['highlight']
        for key in ('bold', 'underline', 'strike', 'box'):
            if run.get(key):
                style[key] = run[key]
        add(literal[start:end], style)
        offset = end
    add(literal[offset:], base)
    return pieces or [{'text': '', **extra}]


def upgrade_segments(segments):
    return [piece for segment in segments for piece in upgrade_segment(segment)]


def upgrade_item(item):
    item = copy.deepcopy(item)
    kind = item.get('kind')
    style = legacy_style(item) if kind in ('math', 'heading', 'paragraph', 'rule', 'margin_note') else clean_style(item.get('style'))
    for key in ('ink_color', 'highlight'):
        item.pop(key, None)
    if style:
        item['style'] = style
    else:
        item.pop('style', None)
    if 'ink_row_colors' in item:
        item['row_colors'] = [hex_color(color) for color in item.pop('ink_row_colors')]
    if 'segments' in item:
        item['segments'] = upgrade_segments(item['segments'])
    if kind == 'table':
        item['rows'] = [[upgrade_segments(cell) for cell in row] for row in item['rows']]
    return item


def upgrade(content):
    """Return a v3 copy of content; v3 input is returned unchanged in structure."""
    if content.get('schema') == SCHEMA:
        return content
    result = {key: value for key, value in content.items() if key != 'pages'}
    result['schema'] = SCHEMA
    result['pages'] = []
    for page in content.get('pages', []):
        page = dict(page)
        page['items'] = [upgrade_item(item) for item in page.get('items', [])]
        result['pages'].append(page)
    return result


def segment_style(segment, item=None):
    """Effective style of a segment, inheriting the item's text colour and highlight."""
    inherited = {k: v for k, v in ((item or {}).get('style') or {}).items() if k in ('color', 'highlight', 'bold')}
    return {**inherited, **(segment.get('style') or {})}


def plain_text(item):
    """Visible text of an item, maths in $…$, for matching and diagnostics."""
    kind = item.get('kind')
    if kind in ('heading', 'paragraph', 'margin_note'):
        return ''.join(s.get('text', '') if 'text' in s else '$' + s['latex'] + '$' for s in item.get('segments', []))
    if kind == 'math':
        return '$' + item['latex'] + '$'
    if kind == 'table':
        return ' '.join(''.join(s.get('text', '') or '$' + s.get('latex', '') + '$' for s in cell)
                        for row in item['rows'] for cell in row)
    return ''


ARROW_COMMANDS = {'→': r'\rightarrow', '↘': r'\searrow', '↓': r'\downarrow', '↙': r'\swarrow',
                  '←': r'\leftarrow', '↖': r'\nwarrow', '↑': r'\uparrow', '↗': r'\nearrow'}


def arrow_marks(page):
    """Glyphs to show around items for the page's (non-inline) annotation arrows: index -> (before, after)."""
    marks = {}
    for arrow in page.get('annotations') or []:
        if arrow.get('kind') != 'annotation_arrow' or arrow.get('inline'):
            continue
        mark = (arrow.get('glyph', '→'), (arrow.get('style') or {}).get('color'))
        marks.setdefault(arrow['from'], ([], []))[1].append(mark)
        marks.setdefault(arrow['to'], ([], []))[0].append(mark)
    return marks


def with_arrow_glyphs(item, marks):
    """Copy of ``item`` with arrow glyphs before/after it (text items, displayed maths)."""
    before, after = marks
    if not before and not after:
        return item
    item = copy.deepcopy(item)
    if item.get('kind') in ('paragraph', 'heading') and item.get('segments') is not None:
        piece = lambda glyph, color: {'text': glyph, **({'style': {'color': color}} if color and color != '000000' else {})}
        item['segments'] = ([piece(g, c) for g, c in before] + ([{'text': ' '}] if before else []) + item['segments'] +
                            ([{'text': ' '}] if after else []) + [piece(g, c) for g, c in after])
    elif item.get('kind') == 'math':
        commands = lambda marks: ' '.join(ARROW_COMMANDS.get(g, r'\rightarrow') for g, _ in marks)
        item['latex'] = ' '.join(filter(None, [commands(before), item['latex'], commands(after)]))
    return item
