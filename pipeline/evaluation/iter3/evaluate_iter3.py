#!/usr/bin/env python3
"""Iteration-3 evaluation of finished runs against hand-written reference answers.

Metrics per image and per set (dev / heldout / local / external / frozen, and heldout_all):
  * CER (whitespace-free, prose lower-cased, LaTeX canonicalised) and prose WER, from notes.md;
  * formula exact match: share of reference formulas found verbatim (after canonicalisation);
  * ink colour: accuracy over aligned tokens, and recall/precision of non-black tokens, from content.json;
  * style recall: highlight / box / underline / separator rule; arrow recall separately;
  * figures: share of reference diagrams that were vectorised with the right type;
  * layout errors: failed geometric checks measured on the compiled notes.pdf;
  * latency: wall-clock seconds per page from document.json timings.

The script never changes a run.  Reference answers live in references/*.json.
"""
from __future__ import annotations

import argparse
import colorsys
import html
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SYMBOLS = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ε', 'varepsilon': 'ε', 'theta': 'θ',
    'lambda': 'λ', 'mu': 'μ', 'pi': 'π', 'sigma': 'σ', 'phi': 'φ', 'varphi': 'φ', 'psi': 'ψ', 'omega': 'ω',
    'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Sigma': 'Σ', 'Omega': 'Ω', 'Phi': 'Φ', 'Lambda': 'Λ',
    'leq': '≤', 'le': '≤', 'leqslant': '≤', 'geq': '≥', 'ge': '≥', 'geqslant': '≥', 'neq': '≠', 'ne': '≠',
    'in': '∈', 'notin': '∉', 'subseteq': '⊆', 'subset': '⊂', 'supseteq': '⊇', 'cup': '∪', 'cap': '∩',
    'times': '×', 'cdot': '·', 'ast': '*', 'cdots': '…', 'ldots': '…', 'dots': '…', 'dotsc': '…',
    'to': '→', 'rightarrow': '→', 'longrightarrow': '→', 'leftarrow': '←', 'gets': '←', 'uparrow': '↑',
    'downarrow': '↓', 'swarrow': '↙', 'searrow': '↘', 'nearrow': '↗', 'nwarrow': '↖',
    'Rightarrow': '⇒', 'implies': '⇒', 'Longrightarrow': '⇒', 'Leftarrow': '⇐', 'Leftrightarrow': '⇔', 'iff': '⇔',
    'sum': '∑', 'prod': '∏', 'int': '∫', 'oint': '∮', 'partial': '∂', 'infty': '∞', 'forall': '∀',
    'exists': '∃', 'pm': '±', 'mid': '|', 'vert': '|', 'lvert': '|', 'rvert': '|', 'lVert': '‖', 'rVert': '‖',
    'neg': '¬', 'land': '∧', 'wedge': '∧', 'lor': '∨', 'vee': '∨', 'approx': '≈', 'equiv': '≡', 'sim': '∼',
    'circ': '∘', 'prime': "'", 'langle': '⟨', 'rangle': '⟩', 'nabla': '∇', 'emptyset': '∅', 'setminus': '∖',
}
DROP = {'left', 'right', 'big', 'Big', 'bigg', 'Bigg', 'bigl', 'bigr', 'Bigl', 'Bigr', 'displaystyle', 'textstyle',
        'limits', 'nolimits', 'quad', 'qquad', 'vec', 'overrightarrow', 'hat', 'bar', 'overline', 'underline',
        'underbrace', 'overbrace', 'tilde', 'widehat', 'mathbb', 'mathcal', 'mathrm', 'mathbf', 'boldsymbol',
        'mathit', 'mathsf', 'text', 'textrm', 'textbf', 'textit', 'operatorname', 'mbox', 'begin', 'end',
        'color', 'textcolor', 'boxed', 'fbox', 'hline', 'middle', 'dfrac', 'tfrac', 'frac', 'sqrt'}
ENVIRONMENTS = re.compile(r'\\(?:begin|end)\{[A-Za-z*]+\}(?:\{[lcr|]+\})?')
ARROW_GLYPHS = set('→←↑↓↙↘↗↖⟶⟵↔')
ARROW_COMMANDS = re.compile(r'\\(?:to|rightarrow|leftarrow|uparrow|downarrow|swarrow|searrow|nearrow|nwarrow|longrightarrow|gets)(?![A-Za-z])')


def braced(text, start):
    """Return the content of the brace group opening at text[start] and the index after it."""
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != '{':
        if start < len(text):
            if text[start] == '\\':
                match = re.match(r'\\[A-Za-z]+|\\.', text[start:])
                return match.group(), start + match.end()
            return text[start], start + 1
        return '', start
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == '\\':
            continue
        if char == '{' and (index == 0 or text[index - 1] != '\\'):
            depth += 1
        elif char == '}' and text[index - 1] != '\\':
            depth -= 1
            if depth == 0:
                return text[start + 1:index], index + 1
    return text[start + 1:], len(text)


def canon_math(latex):
    """Map equivalent LaTeX spellings to one whitespace-free symbol string."""
    text = unicodedata.normalize('NFKC', latex).strip().strip('$')
    text = text.replace('−', '-').replace('–', '-').replace('\u2009', ' ')
    text = ENVIRONMENTS.sub(' ', text)
    text = re.sub(r'\\(?:color|textcolor)\{[^{}]*\}', '', text)
    text = re.sub(r'\\[,;:! ]|~', ' ', text)
    text = text.replace(r'\{', '⦃').replace(r'\}', '⦄').replace(r'\|', '‖').replace(r'\%', '%')
    text = text.replace('^{\\prime}', "'").replace('^\\prime', "'")
    # Structural commands become plain notation so 1/y and \frac{1}{y} compare equal.
    output = ''
    index = 0
    while index < len(text):
        match = re.match(r'\\([A-Za-z]+)', text[index:])
        if match:
            name = match.group(1)
            index += match.end()
            if name in {'frac', 'dfrac', 'tfrac'}:
                numerator, index = braced(text, index)
                denominator, index = braced(text, index)
                numerator, denominator = canon_math(numerator), canon_math(denominator)
                wrap = lambda value: value if len(value) <= 1 else '(' + value + ')'
                output += wrap(numerator) + '/' + wrap(denominator)
            elif name == 'sqrt':
                body, index = braced(text, index)
                output += '√(' + canon_math(body) + ')'
            elif name in SYMBOLS:
                output += SYMBOLS[name]
            elif name in DROP:
                continue
            else:
                output += name  # \log, \min, \sin, unknown commands keep their name
            continue
        if text[index] == '\\':
            index += 2
            continue
        output += text[index]
        index += 1
    output = output.replace('{', '').replace('}', '').replace('&', '').replace('\\', '')
    output = output.replace('⦃', '{').replace('⦄', '}').replace('*', '·').replace('∗', '·')
    output = re.sub(r'\s+', '', output)
    output = output.replace('<=', '≤').replace('>=', '≥').replace('=>', '⇒').replace('->', '→')
    output = re.sub(r'\.(?=$)', '', output)
    return output


def canon_text(text, lower=True):
    text = unicodedata.normalize('NFKC', html.unescape(text))
    for old, new in {'①': '(1)', '②': '(2)', '③': '(3)', '⇒': '⇒', '=>': '⇒', '->': '→', '<-': '←',
                     '−': '-', '–': '-', '—': '-', '’': "'", '“': '"', '”': '"', '•': ''}.items():
        text = text.replace(old, new)
    text = re.sub(r'^\s*(?:#+|[*\-]\s)\s*', '', text)
    text = text.replace('**', '')
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower() if lower else text


MATH = re.compile(r'(?<!\\)\$(.+?)(?<!\\)\$')


def parts(line):
    """Split a Markdown line into ('text'|'math', value) parts."""
    result = []
    position = 0
    for match in MATH.finditer(line):
        if match.start() > position:
            result.append(('text', line[position:match.start()]))
        result.append(('math', match.group(1)))
        position = match.end()
    if position < len(line):
        result.append(('text', line[position:]))
    return result


def canonical_line(line, lower=True):
    return ''.join(canon_math(v) if kind == 'math' else canon_text(v, lower).replace(' ', '') for kind, v in parts(line))


def prose_words(line):
    return [word for kind, value in parts(line) if kind == 'text' for word in re.findall(r'[a-z0-9]+', canon_text(value))]


def edit_distance(a, b):
    """Levenshtein distance with a vectorised row update."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    b_codes = np.array([ord(c) for c in b])
    previous = np.arange(len(b) + 1)
    offsets = np.arange(len(b) + 1)
    for i, char in enumerate(a, 1):
        substitution = previous[:-1] + (b_codes != ord(char))
        current = np.empty_like(previous)
        current[0] = i
        current[1:] = np.minimum(previous[1:] + 1, substitution)
        current = np.minimum.accumulate(current - offsets) + offsets
        previous = current
    return int(previous[-1])


def word_distance(a, b):
    vocabulary = {word: chr(0x4E00 + i) for i, word in enumerate(sorted(set(a) | set(b)))}
    return edit_distance(''.join(vocabulary[w] for w in a), ''.join(vocabulary[w] for w in b))


# --------------------------------------------------------------------------- notes.md


def markdown_pages(text):
    pages = re.split(r'\n\n---\n\n', text.strip())
    result = []
    for page in pages:
        lines = []
        page = re.sub(r'\$\$\s*\n?(.*?)\n?\s*\$\$', lambda m: '$' + ' '.join(m.group(1).split('\n')) + '$', page, flags=re.S)
        for raw in page.split('\n'):
            line = raw.strip()
            if not line or re.fullmatch(r'!\[[^\]]*\]\([^)]*\)', line) or line.startswith('<img') or re.fullmatch(r'\*{3,}|<hr\s*/?>', line):
                continue
            if line.startswith('|'):
                cells = [cell.strip() for cell in re.split(r'(?<!\\)\|', line.strip('|'))]
                if all(re.fullmatch(r':?-{3,}:?', c) or not c for c in cells):
                    continue
                line = ' '.join(cell for cell in cells if cell)
            line = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', line)
            # Unescape Markdown punctuation outside math; drop inline HTML styling tags.
            pieces = []
            for kind, value in parts(line):
                if kind == 'math':
                    pieces.append('$' + value + '$')
                else:
                    value = re.sub(r'<[^>]+>', '', value)
                    value = re.sub(r'(?<!\\)\*\*', '', value)
                    value = re.sub(r'\\([\\`*_\[\]$#~|])', r'\1', value)
                    pieces.append(html.unescape(value))
            line = ''.join(pieces).replace('<br>', ' ')
            line = re.sub(r'</?[a-z][^>]*>', '', line)
            if line.strip():
                lines.append(line)
        result.append(lines)
    return result


# --------------------------------------------------------------------------- content.json

def hex_name(value):
    if not value or not isinstance(value, str) or not re.fullmatch(r'#?[0-9A-Fa-f]{6}', value):
        return 'black'
    value = value.lstrip('#')
    r, g, b = (int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < .22 or s < .28:
        return 'black'
    degrees = h * 360
    for limit, name in [(15, 'red'), (45, 'orange'), (70, 'yellow'), (165, 'green'), (200, 'cyan'), (255, 'blue'),
                        (345, 'purple'), (361, 'red')]:
        if degrees < limit:
            return name
    return 'red'


def style_of(value):
    style = dict(value.get('style') or {})
    if 'color' not in style and value.get('ink_color'):
        style['color'] = value['ink_color']
    if 'highlight' not in style and value.get('highlight'):
        style['highlight'] = value['highlight'] if isinstance(value['highlight'], str) else 'FFF47A'
    return style


def segment_runs(segment, inherited):
    """Yield (text, style) runs for one segment, splitting at ink runs."""
    style = {**inherited, **{k: v for k, v in style_of(segment).items() if v not in (None, False)}}
    if 'latex' in segment:
        yield '$' + segment['latex'] + '$', style
        return
    literal = segment.get('text', '')
    offset = 0
    for run in sorted(segment.get('ink_runs', []) + segment.get('runs', []), key=lambda r: r['start']):
        if run['start'] > offset:
            yield literal[offset:run['start']], style
        run_style = dict(style)
        if run.get('color'):
            run_style['color'] = run['color']
        if run.get('highlight'):
            run_style['highlight'] = run['highlight'] if isinstance(run['highlight'], str) else 'FFF47A'
        for key in ('bold', 'underline', 'strike', 'box'):
            if run.get(key):
                run_style[key] = run[key]
        run_style.update(run.get('style') or {})
        yield literal[run['start']:run['end']], run_style
        offset = max(offset, run['end'])
    if offset < len(literal):
        yield literal[offset:], style


def item_runs(item):
    """Return [(text, style)] for one note item; math items keep $ delimiters."""
    inherited = {k: v for k, v in style_of(item).items() if k in ('color', 'highlight', 'bold', 'underline', 'box')}
    kind = item.get('kind')
    if kind in ('paragraph', 'heading', 'margin_note'):
        return [run for segment in item.get('segments', []) for run in segment_runs(segment, inherited)]
    if kind == 'math':
        rows = item.get('row_colors') or item.get('ink_row_colors')
        if rows:
            pieces = re.split(r'\\\\', item['latex'])
            if len(pieces) == len(rows):
                return [('$' + piece + '$', {**inherited, 'color': color or inherited.get('color')}) for piece, color in zip(pieces, rows)]
        return [('$' + item['latex'] + '$', inherited)]
    if kind == 'table':
        return [run for row in item.get('rows', []) for cell in row for segment in cell
                for run in segment_runs(segment, inherited)]
    return []


def item_text(item):
    return ''.join(text for text, _ in item_runs(item))


def tokens(text, style):
    result = []
    for kind, value in parts(text) if '$' in text else [('text', text)]:
        cleaned = re.sub(r'\\[A-Za-z]+', ' ', value) if kind == 'math' else value
        for word in re.findall(r'[A-Za-z0-9]+', cleaned):
            result.append((word.lower(), hex_name(style.get('color'))))
    return result


def reference_tokens(line):
    raw = line['text']
    colors = [line.get('color', 'black')] * len(raw)
    for run in line.get('runs', []):
        starts = [m.start() for m in re.finditer(re.escape(run['text']), raw)]
        if len(starts) > run.get('occurrence', 0):
            start = starts[run.get('occurrence', 0)]
            colors[start:start + len(run['text'])] = [run['color']] * len(run['text'])
    result = []
    for match in re.finditer(r'\\[A-Za-z]+|[A-Za-z0-9]+', raw):
        if match.group().startswith('\\'):
            continue
        result.append((match.group().lower(), colors[match.start()]))
    return result


def similar(a, b):
    a, b = canonical_line(a), canonical_line(b)
    if not a or not b:
        return False
    return a in b or b in a or SequenceMatcher(None, a, b, autojunk=False).ratio() >= .6


# --------------------------------------------------------------------------- PDF layout checks


class PdfText:
    def __init__(self, path):
        import pypdfium2 as pdfium
        self.document = pdfium.PdfDocument(str(path))
        self.pages = []
        for index in range(len(self.document)):
            page = self.document[index]
            text = page.get_textpage()
            count = text.count_chars()
            chars = text.get_text_range(0, count) if count else ''
            boxes = [text.get_charbox(i) for i in range(count)]
            visible = [b for c, b in zip(chars, boxes) if not c.isspace() and b[2] > b[0]]
            left = min((b[0] for b in visible), default=0)
            right = max((b[2] for b in visible), default=1)
            self.pages.append({'chars': chars, 'boxes': boxes, 'left': left, 'right': right})

    def find(self, needle, occurrence=0, pages=None):
        pattern = re.compile(r'\s*'.join(re.escape(c) for c in needle.replace(' ', '')), re.I)
        found = []
        for number, page in enumerate(self.pages):
            if pages is not None and number not in pages:
                continue
            text = page['chars'].replace('\ufb01', 'fi').replace('\ufb02', 'fl')
            # Ligature expansion shifts offsets; map positions through the original string instead.
            mapping = []
            expanded = ''
            for i, c in enumerate(page['chars']):
                piece = {'\ufb01': 'fi', '\ufb02': 'fl', '\ufb00': 'ff', '\ufb03': 'ffi', '\ufb04': 'ffl'}.get(c, c)
                expanded += piece
                mapping.extend([i] * len(piece))
            for match in pattern.finditer(expanded):
                index = mapping[match.start()]
                box = page['boxes'][index]
                found.append({'page': number, 'x': box[0], 'y': box[3], 'height': box[3] - box[1],
                              'width': page['right'] - page['left'], 'left': page['left']})
        return found[occurrence] if len(found) > occurrence else None


def layout_check(pdf, check, page_numbers):
    kind = check['type']
    if kind == 'separate_lines':
        a = pdf.find(check['a'], check.get('a_occurrence', 0), page_numbers)
        b = pdf.find(check['b'], check.get('b_occurrence', 0), page_numbers)
        if not a or not b:
            return False, 'anchor_missing'
        return a['page'] != b['page'] or abs(a['y'] - b['y']) > .5 * max(a['height'], b['height'], 1), None
    if kind == 'not_centered':
        a = pdf.find(check['text'], check.get('occurrence', 0), page_numbers)
        if not a:
            return False, 'anchor_missing'
        return (a['x'] - a['left']) < .15 * a['width'], None
    if kind == 'left_aligned':
        a = pdf.find(check['a'], check.get('a_occurrence', 0), page_numbers)
        b = pdf.find(check['b'], check.get('b_occurrence', 0), page_numbers)
        if not a or not b:
            return False, 'anchor_missing'
        return abs(a['x'] - b['x']) <= .03 * a['width'], None
    if kind == 'below':
        a = pdf.find(check['a'], check.get('a_occurrence', 0), page_numbers)
        b = pdf.find(check['b'], check.get('b_occurrence', 0), page_numbers)
        if not a or not b:
            return False, 'anchor_missing'
        return (b['page'], -b['y']) > (a['page'], -a['y']), None
    raise ValueError('Unknown layout check ' + kind)


def pdf_pages_for_source(run, count):
    """Map each source photo to its PDF pages using the SOURCE_PAGE markers in compile.log."""
    try:
        log = (run / 'compile.log').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return [None] * count
    starts = {int(p): int(n) - 1 for p, n in re.findall(r'SOURCE_PAGE_(\d+)_(\d+)', log)}
    if not starts:
        return [None] * count
    total = None
    result = []
    ordered = [starts.get(i) for i in range(count)]
    for index, start in enumerate(ordered):
        following = [s for s in ordered[index + 1:] if s is not None]
        end = following[0] if following else 10 ** 6
        result.append(set(range(start, end)) if start is not None else None)
    return result


# --------------------------------------------------------------------------- evaluation


GREEK = set('αβγδεθλμπσφψωΓΔΘΣΩΦΛη')


def ref_canon_case(lines):
    return ''.join(canonical_line(line, lower=False) for line in lines)


def error_types(ref, out):
    """Classify the character edits between the reference and the output (case kept) into error types."""
    counts = {}

    def add(kind, n=1):
        counts[kind] = counts.get(kind, 0) + n
    for op, i1, i2, j1, j2 in SequenceMatcher(None, ref, out, autojunk=False).get_opcodes():
        if op == 'equal':
            continue
        a, b = ref[i1:i2], out[j1:j2]
        both = a + b
        if '^' in both:
            kind = 'superscript'
        elif '_' in both:
            kind = 'subscript'
        elif any(c in GREEK for c in both):
            kind = 'greek'
        elif ('.' in both or ',' in both) and any(c.isdigit() for c in ref[max(0, i1 - 1):i2 + 1] + out[max(0, j1 - 1):j2 + 1]):
            kind = 'decimal_point'
        elif any(c.isdigit() for c in both):
            kind = 'digit'
        elif any(c.isalpha() for c in both):
            kind = 'letter'
        else:
            kind = 'symbol'
        tag = {'replace': 'wrong', 'delete': 'missing', 'insert': 'extra'}[op]
        add(f'{kind}:{tag}', max(len(a), len(b)))
    return counts


def evaluate_page(reference, md_lines, items, pdf, pdf_pages):
    ref_lines = [line['text'] for line in reference['lines']]
    ref_canon = ''.join(canonical_line(line) for line in ref_lines)
    out_canon = ''.join(canonical_line(line) for line in md_lines)
    char_errors = edit_distance(ref_canon, out_canon)
    ref_words = [w for line in ref_lines for w in prose_words(line)]
    out_words = [w for line in md_lines for w in prose_words(line)]
    word_errors = word_distance(ref_words, out_words)

    out_case = ''.join(canonical_line(line, lower=False) for line in md_lines)
    formulas = [value for line in ref_lines for kind, value in parts(line) if kind == 'math' and len(canon_math(value)) >= 2]
    matched = [f for f in formulas if canon_math(f) in out_case]

    ref_tokens = [t for line in reference['lines'] for t in reference_tokens(line)]
    out_tokens = [t for item in items for text, style in item_runs(item) for t in tokens(text, style)]
    matcher = SequenceMatcher(None, [t[0] for t in ref_tokens], [t[0] for t in out_tokens], autojunk=False)
    aligned = correct = ref_colored = ref_colored_hit = out_colored = out_colored_hit = 0
    black_aligned = miscolored = 0
    confusion = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            expected, got = ref_tokens[block.a + k][1], out_tokens[block.b + k][1]
            aligned += 1
            correct += expected == got
            if expected != got:
                confusion[f'{expected}>{got}'] = confusion.get(f'{expected}>{got}', 0) + 1
            if expected == 'black':
                black_aligned += 1
                miscolored += got != 'black'
            if expected != 'black':
                ref_colored += 1
                ref_colored_hit += expected == got
            if got != 'black':
                out_colored += 1
                out_colored_hit += expected == got

    # Styles from content.json runs.
    styled = [(text, style) for item in items for text, style in item_runs(item)]
    style_results = []
    for style in reference.get('styles', []):
        kind = style['type']
        if kind == 'rule':
            hit = False
            previous = None
            for item in items:
                if item.get('kind') == 'rule' and previous is not None and canon_text(style['after']).replace(' ', '') in canonical_line(item_text(previous)):
                    hit = True
                if item.get('kind') != 'rule':
                    previous = item
        else:
            key = {'highlight': 'highlight', 'box': 'box', 'underline': 'underline', 'bold': 'bold'}[kind]
            candidates = [text for text, s in styled if s.get(key)]
            candidates += [item_text(item) for item in items if (item.get('style') or {}).get(key)]
            target = style['text']
            if '\\' in target and '$' not in target:
                target = '$' + target + '$'      # a formula written without delimiters in the reference
            hit = any(similar(target, text) for text in candidates)
        style_results.append({'type': kind, 'text': style.get('text', style.get('after')), 'hit': bool(hit)})

    arrow_results = []
    explicit = [item for item in items if item.get('kind') == 'annotation_arrow']
    for arrow in reference.get('arrows', []):
        hit = False
        for item in explicit:
            ends = [item.get('from_text', ''), item.get('to_text', '')]
            if any(similar(arrow['from'], e) or similar(arrow['to'], e) for e in ends if e):
                hit = True
        for item in items:
            text = item_text(item)
            has_arrow = any(c in ARROW_GLYPHS for c in text) or ARROW_COMMANDS.search(text)
            if has_arrow and (similar(arrow['from'], text) or similar(arrow['to'], text)):
                hit = True
        arrow_results.append({'from': arrow['from'], 'to': arrow['to'], 'hit': hit})

    figures = reference.get('figures', [])
    raster = sum(item.get('kind') == 'figure' for item in items)
    diagrams = [item.get('diagram_type') for item in items if item.get('kind') == 'diagram']
    vectorised = 0
    remaining = list(diagrams)
    for figure in figures:
        if figure['type'] in remaining:
            remaining.remove(figure['type'])
            vectorised += 1

    layout_results = []
    for check in reference.get('layout_checks', []):
        if pdf is None:
            ok, note = False, 'pdf_missing'
        else:
            ok, note = layout_check(pdf, check, pdf_pages)
        layout_results.append({**check, 'ok': bool(ok), **({'note': note} if note else {})})

    return {
        'reference_chars': len(ref_canon), 'char_errors': char_errors, 'cer': round(char_errors / max(1, len(ref_canon)), 4),
        'reference_words': len(ref_words), 'word_errors': word_errors, 'wer': round(word_errors / max(1, len(ref_words)), 4),
        'formulas': len(formulas), 'formulas_matched': len(matched),
        'formulas_missed': [f for f in formulas if f not in matched],
        'color_aligned': aligned, 'color_correct': correct,
        'colored_reference': ref_colored, 'colored_reference_hit': ref_colored_hit,
        'colored_output': out_colored, 'colored_output_hit': out_colored_hit,
        'black_aligned': black_aligned, 'miscolored': miscolored, 'color_confusion': confusion,
        'error_types': error_types(ref_canon_case(ref_lines), out_case),
        'styles': style_results, 'arrows': arrow_results,
        'figures': len(figures), 'figure_items': raster + len(diagrams), 'figures_vectorised': vectorised,
        'layout': layout_results, 'layout_errors': sum(not r['ok'] for r in layout_results),
    }


def evaluate_run(run, references):
    run = Path(run)
    document = json.loads((run / 'document.json').read_text(encoding='utf-8'))
    content = json.loads((run / 'content.json').read_text(encoding='utf-8'))
    md_pages = markdown_pages((run / 'notes.md').read_text(encoding='utf-8'))
    pdf = PdfText(run / 'notes.pdf') if (run / 'notes.pdf').is_file() else None
    page_map = pdf_pages_for_source(run, len(document['pages']))
    timings = document.get('timings', {})
    results = []
    for index, page in enumerate(document['pages']):
        stem = Path(page['source_name']).stem
        reference = references.get(stem)
        if reference is None:
            continue
        content_page = content['pages'][index] if index < len(content['pages']) else {}
        # Page-level annotation arrows (IR v3) count as explicit arrow items.
        items = content_page.get('items', []) + content_page.get('annotations', [])
        md_lines = md_pages[index] if index < len(md_pages) else []
        result = evaluate_page(reference, md_lines, items, pdf, page_map[index])
        result.update(id=reference['id'], set=reference['set'], kind=reference['kind'])
        results.append(result)
    wall = timings.get('wall_total')
    return {'run': str(run), 'pages': len(document['pages']), 'timings': timings,
            'seconds_per_page': round(wall / max(1, len(document['pages'])), 2) if wall else None,
            'results': results}


def merged(results, key):
    out = {}
    for r in results:
        for k, v in (r.get(key) or {}).items():
            out[k] = out.get(k, 0) + v
    return out


def aggregate(results):
    def total(key):
        return sum(r[key] for r in results)
    styles = [s for r in results for s in r['styles']]
    arrows = [a for r in results for a in r['arrows']]
    layout = [c for r in results for c in r['layout']]
    by_type = {}
    for s in styles:
        by_type.setdefault(s['type'], [0, 0])
        by_type[s['type']][0] += s['hit']
        by_type[s['type']][1] += 1
    return {
        'images': len(results),
        'cer': round(total('char_errors') / max(1, total('reference_chars')), 4),
        'wer': round(total('word_errors') / max(1, total('reference_words')), 4),
        'formula_match': round(total('formulas_matched') / max(1, total('formulas')), 4),
        'formulas': f"{total('formulas_matched')}/{total('formulas')}",
        'color_accuracy': round(total('color_correct') / max(1, total('color_aligned')), 4),
        'miscolor_rate': round(total('miscolored') / max(1, total('black_aligned')), 4),
        'color_confusion': merged(results, 'color_confusion'),
        'error_types': dict(sorted(merged(results, 'error_types').items(), key=lambda kv: -kv[1])),
        'colored_recall': round(total('colored_reference_hit') / max(1, total('colored_reference')), 4),
        'colored_precision': round(total('colored_output_hit') / max(1, total('colored_output')), 4),
        'style_recall': round(sum(s['hit'] for s in styles) / max(1, len(styles)), 4),
        'style_by_type': {k: f'{v[0]}/{v[1]}' for k, v in sorted(by_type.items())},
        'arrow_recall': round(sum(a['hit'] for a in arrows) / max(1, len(arrows)), 4) if arrows else None,
        'arrows': f"{sum(a['hit'] for a in arrows)}/{len(arrows)}",
        'figures_vectorised': f"{total('figures_vectorised')}/{total('figures')}",
        'layout_errors': f"{sum(not c['ok'] for c in layout)}/{len(layout)}",
    }


def load_references(directories=(HERE / 'references', HERE.parent / 'iter4' / 'references')):
    references = {}
    for path in sorted(p for directory in directories for p in Path(directory).glob('*.json')):
        reference = json.loads(path.read_text(encoding='utf-8'))
        references[Path(reference['image']).stem] = reference
    return references


def table(summary):
    keys = ['images', 'cer', 'wer', 'formulas', 'formula_match', 'color_accuracy', 'miscolor_rate', 'colored_recall', 'colored_precision',
            'style_recall', 'arrows', 'figures_vectorised', 'layout_errors', 'seconds_per_page']
    rows = ['| set | ' + ' | '.join(keys) + ' |', '|' + '---|' * (len(keys) + 1)]
    for name, values in summary.items():
        rows.append('| ' + name + ' | ' + ' | '.join(str(values.get(k)) for k in keys) + ' |')
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', type=Path, help='Finished pipeline output directories')
    parser.add_argument('--label', default='run')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    references = load_references()
    runs = [evaluate_run(run, references) for run in args.runs]
    results = [r for run in runs for r in run['results']]
    summary = {}
    # Held-out groups: the iteration-2 uploads (heldout), the earlier-iteration local photos (local),
    # openly licensed web photos looked at during fixes (external) and web photos never looked at
    # during fixes (frozen).  heldout_all is all four together.
    groups = {'dev': ('dev',), 'heldout': ('heldout',), 'local': ('local',), 'external': ('external',),
              'frozen': ('frozen',), 'heldout_all': ('heldout', 'local', 'external', 'frozen'),
              # iteration 4: new openly licensed web photos (held out) and a new frozen set scored once
              'web': ('web',), 'frozen2': ('frozen2',),
              'nondev_all': ('heldout', 'local', 'external', 'frozen', 'web')}
    for name, sets in groups.items():
        subset = [r for r in results if r['set'] in sets]
        if subset:
            summary[name] = aggregate(subset)
            pages = [run for run in runs if any(r['set'] in sets for r in run['results'])]
            seconds = [run['seconds_per_page'] for run in pages if run['seconds_per_page']]
            summary[name]['seconds_per_page'] = round(sum(seconds) / len(seconds), 2) if seconds else None
    report = {'label': args.label, 'summary': summary, 'runs': runs}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(table(summary))
    for r in results:
        print(f"{r['id']:>14}: CER {r['cer']:.3f} WER {r['wer']:.3f} formulas {r['formulas_matched']}/{r['formulas']} "
              f"colour {r['color_correct']}/{r['color_aligned']} coloured {r['colored_reference_hit']}/{r['colored_reference']} "
              f"styles {sum(s['hit'] for s in r['styles'])}/{len(r['styles'])} arrows {sum(a['hit'] for a in r['arrows'])}/{len(r['arrows'])} "
              f"layout errors {r['layout_errors']}/{len(r['layout'])}")


if __name__ == '__main__':
    main()
