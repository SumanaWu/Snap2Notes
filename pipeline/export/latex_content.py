#!/usr/bin/env python3
"""Automatic, content-only transcription: native LaTeX mathematics, text, tables and real figures."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
from export.font_support import latex_font_setup
from export.markdown_content import make_markdown
from export.scene_export import scene_tikz
from export.note_ir import DEFAULT_HIGHLIGHT, segment_style, upgrade
from reconstruction.document_layout import aligned_parts, item_box, plan_page

ROOT=Path(__file__).resolve().parents[1]
MATH_MAP={'≤':r'\leq ','≥':r'\geq ','≠':r'\neq ','∈':r'\in ','∉':r'\notin ',
          '∀':r'\forall ','∃':r'\exists ','¬':r'\neg ','∑':r'\sum ','∫':r'\int ',
          '→':r'\to ','⇒':r'\Rightarrow ','←':r'\leftarrow ','↑':r'\uparrow ','↓':r'\downarrow ','↔':r'\leftrightarrow ','↘':r'\searrow ','↙':r'\swarrow ','↗':r'\nearrow ','↖':r'\nwarrow ','⇐':r'\Leftarrow ','⇔':r'\Leftrightarrow ','×':r'\times ','÷':r'\div ','Σ':r'\Sigma ',
          'Γ':r'\Gamma ','δ':r'\delta ','α':r'\alpha ','β':r'\beta ','θ':r'\theta ',
          '∧':r'\land ','∨':r'\lor ','⊂':r'\subset ','∞':r'\infty '}
MATH_HOMOGLYPHS=str.maketrans({'А':'A','В':'B','С':'C','Е':'E','Н':'H','К':'K','М':'M','О':'O','Р':'P','Т':'T','Х':'X',
                             'а':'a','с':'c','е':'e','о':'o','р':'p','х':'x','у':'y','і':'i','Г':'Γ'})


def text_tex(s):
    parts=[]
    for c in str(s):
        if c in MATH_MAP:parts.append(r'\('+MATH_MAP[c].strip()+r'\)')
        else:parts.append({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$',
                           '#':r'\#','_':r'\_','{':r'\{','}':r'\}','^':r'\textasciicircum{}',
                           '~':r'\textasciitilde{}','•':r'\textbullet{}'}.get(c,c))
    return ''.join(parts)


def math_text(s):
    s=str(s).strip().translate(MATH_HOMOGLYPHS).replace('−','-').replace('–','-').replace('—','-')
    supers={'⁰':'0','¹':'1','²':'2','³':'3','⁴':'4','⁵':'5','⁶':'6','⁷':'7','⁸':'8','⁹':'9','ⁿ':'n'}
    s=re.sub('['+''.join(supers)+']+',lambda m:'^{'+''.join(supers[c] for c in m.group())+'}',s)
    s=unicodedata.normalize('NFKC',s)
    for c,v in MATH_MAP.items():s=s.replace(c,v)
    for word,command in [('implies',r'\Rightarrow'),('iff',r'\Leftrightarrow'),('xor',r'\oplus'),
                         ('and',r'\land'),('not',r'\neg'),('or',r'\lor')]:
        s=re.sub(r'\b'+word+r'\b',lambda _:command+' ',s,flags=re.I)
    s=s.replace('>=',r'\geq ').replace('<=',r'\leq ').replace('!=',r'\neq ').replace('*',r'\cdot ')
    s=re.sub(r'(?<![A-Za-z0-9])(-?\d+)\s*/\s*(\d+)(?![A-Za-z0-9])',lambda m:r'\frac{'+m.group(1)+'}{'+m.group(2)+'}',s)
    s=re.sub(r'\^\s*([A-Za-z0-9]+)',r'^{\1}',s)
    s=s.replace('%',r'\%').replace('％',r'\%').replace('€',r'\in ')
    s=re.sub(r'(?<!\\)\b(sin|cos|tan|log|ln|lim)\b',lambda m:'\\'+m.group(),s)
    s=re.sub(r'(?<!\\)\b([a-zA-Z]{4,})\b',lambda m:m.group() if set(m.group().lower())<=set('uvwxyznpk') else r'\text{'+m.group()+'}',s)
    return s


def fit_array_columns(s):
    """Widen an array's column spec to the cells actually written (a 12-column spec with 16
    entries per row is a model miscount, and LaTeX rejects the extra alignment tabs)."""
    def widen(match):
        spec, body = match.group(1), match.group(2)
        if r'\begin' in body:
            return match.group(0)
        columns = re.findall(r'[lcr]', spec)
        needed = max(row.count('&') for row in re.split(r'\\\\', body)) + 1
        if not columns or needed <= len(columns):
            return match.group(0)
        return r'\begin{array}{' + spec + columns[-1] * (needed - len(columns)) + '}' + body + r'\end{array}'
    return re.sub(r'\\begin\{array\}\{([^{}]*)\}(.*?)\\end\{array\}', widen, s, flags=re.S)


def clean_math(s):
    s=s.strip().strip('$').strip().translate(MATH_HOMOGLYPHS)
    for char,command in MATH_MAP.items():s=s.replace(char,command)
    for a,b in [(r'\[',''),(r'\]',''),(r'\(',' '),(r'\)',' '),
                (r'\begin{align*}',r'\begin{aligned}'),(r'\end{align*}',r'\end{aligned}'),
                (r'\begin{align}',r'\begin{aligned}'),(r'\end{align}',r'\end{aligned}')]:s=s.replace(a,b)
    s=re.sub(r'\\(?:label|tag)\{[^{}]*\}','',s)
    s=re.sub(r'\\(?:hspace|vspace)\*?\{[^{}]*\}',' ',s)
    s=s.replace('>=',r'\geq ').replace('<=',r'\leq ')
    s=re.sub(r'(?<!\\)%',r'\%',s)
    depth=0;balanced=True
    for token in re.finditer(r'\\(left|right)(?![A-Za-z])',s):
        depth+=1 if token.group(1)=='left' else -1
        if depth<0:balanced=False
    if depth or not balanced:s=re.sub(r'\\(?:left|right|middle)(?![A-Za-z])\s*', '',s)
    if not re.search(r'\\begin\{(?:aligned|array|cases|[pbvBV]?matrix)',s):s=s.replace('&',r'\;')
    s=fit_array_columns(s)
    s=s.replace(r'\degree',r'^{\circ}')
    s=re.sub(r'\\(Gamma|Sigma|Delta|Theta|Omega|alpha|beta|gamma|delta)(?:arrow|rightarrow)',lambda m:'\\'+m.group(1)+r'\to ',s)
    s=re.sub(r'\\textcircled\{([^{}]*)\}',lambda m:r'\text{\textcircled{'+m.group(1)+'}}',s)
    if not re.search(r'\\(?:text|mathrm|operatorname)\s*\{',s):
        s=re.sub(r'(?<![\\A-Za-z{])([A-Za-z]{4,}(?:-[A-Za-z]+)*)(?![A-Za-z])',
                 lambda m:r'\text{'+m.group(1)+'}' if m.group(1).casefold() not in {'limsup','liminf'} and not set(m.group(1).lower())<=set('uvwxyznpk') else m.group(1),s)
    return s


def math_risk(s):
    if not s or len(s)>1400:return 100
    if re.search(r'\\(?:input|include|write|openout|read|def|catcode|usepackage|includegraphics|special|csname)\b',s):return 100
    depth=0
    for c in re.sub(r'\\[{}]','',s):
        depth+=(c=='{')-(c=='}')
        if depth<0:return 100
    if depth:return 100
    if s.count(r'\begin')!=s.count(r'\end'):return 100
    if re.search(r'(.{2,60})\1{5,}',s):return 100
    if re.search(r'[\u4e00-\u9fff]',s):return 40
    if len(re.findall(r'\\(?:text|mathrm|mathsf)\{',s))>25:return 100
    return max(0,len(s)-600)/100


PREAMBLE=r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{fontspec,xeCJK,amsmath,amssymb,graphicx,booktabs,array,adjustbox,enumitem,tabularx,xcolor}
\usepackage[normalem]{ulem}
__NOTES_FONTS__
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.8}
\begin{document}
'''


def ink_command(color):
    if isinstance(color, str) and re.fullmatch(r'[0-9A-Fa-f]{6}', color):
        return r'\color[HTML]{' + color.upper() + '}'
    return ''


def ink_tex(body, color):
    tint = ink_command(color)
    return '{' + tint + body + '}' if tint else body


def math_color(item):
    return (item.get('style') or {}).get('color') or item.get('ink_color')


def highlight_tex(body, color):
    """Highlight with any colour; ``True`` (older caches) means the default yellow."""
    if not color:
        return body
    color = color if isinstance(color, str) and re.fullmatch(r'[0-9A-Fa-f]{6}', color) else DEFAULT_HIGHLIGHT
    return r'{\setlength{\fboxsep}{1pt}\colorbox[HTML]{' + color.upper() + r'}{\strut ' + body + '}}'


def box_tex(body, box, fill=None):
    if not box:
        return body
    color = (box.get('color') if isinstance(box, dict) else None) or '000000'
    fill = fill if isinstance(fill, str) and re.fullmatch(r'[0-9A-Fa-f]{6}', fill) else 'FFFFFF'
    return (r'{\setlength{\fboxsep}{2pt}\setlength{\fboxrule}{.6pt}\fcolorbox[HTML]{' + color.upper() + '}{' +
            fill.upper() + r'}{\strut ' + body + '}}')


def styled_tex(body, style, math=False):
    """Wrap one run of TeX in its IR style: weight, lines, colour, then highlight and box."""
    if style.get('bold'):
        body = (r'{\boldmath ' + body + '}') if math else r'\textbf{' + body + '}'
    if style.get('strike'):
        body = r'\sout{' + body + '}'
    if style.get('underline'):
        body = r'\uline{' + body + '}'
    body = ink_tex(body, style.get('color'))
    if style.get('box'):
        return box_tex(body, style['box'], style.get('highlight'))
    return highlight_tex(body, style.get('highlight'))


def framed_part(latex, color):
    """Turn ``\\boxed{…}`` (a frame around one side of a relation) into a coloured frame."""
    start = latex.find(r'\boxed{')
    if start < 0:
        return latex
    depth, end = 0, None
    for index in range(start + 6, len(latex)):
        if latex[index] == '{' and latex[index - 1] != '\\':
            depth += 1
        elif latex[index] == '}' and latex[index - 1] != '\\':
            depth -= 1
            if depth == 0:
                end = index
                break
    if end is None:
        return latex
    inner = latex[start + 7:end]
    return (latex[:start] + r'\mbox{\setlength{\fboxsep}{2pt}\fcolorbox[HTML]{' + color + r'}{FFFFFF}{$\displaystyle ' +
            inner + '$}}' + latex[end + 1:])


def part_box(latex, style):
    """Apply a partial frame; returns the formula and the style left for the whole formula."""
    box = style.get('box')
    if isinstance(box, dict) and box.get('part'):
        return framed_part(latex, box.get('color', '000000')), {k: v for k, v in style.items() if k != 'box'}
    return latex, style


def display_math_tex(item):
    latex = item['latex']
    colors = item.get('row_colors') or item.get('ink_row_colors') or []
    parts = aligned_parts(latex) if colors else None
    if parts and len(parts[1]) == len(colors):
        rows = []
        for row, color in zip(parts[1], colors):
            tint = ink_command(color)
            rows.append(tint + re.sub(r'(?<!\\)&', lambda m: '&' + tint, row))
        latex = parts[0] + r'\\'.join(rows) + parts[2]
    latex, style = part_box(latex, segment_style(item))
    return styled_tex(r'$\displaystyle ' + latex + '$', style, math=True)


def segment_tex(segment, item=None):
    style = segment_style(segment, item)
    if 'latex' in segment:
        latex, style = part_box(segment['latex'], style)
        return styled_tex(r'\(' + latex + r'\)', style, math=True)
    literal = segment.get('text', '')
    if style.get('highlight') and not style.get('box') and ' ' in literal.strip():
        # A colour box cannot break across lines: highlight word by word so long
        # highlighted phrases still wrap.
        words = re.findall(r'\S+\s*|\s+', literal)
        return r'\allowbreak '.join(styled_tex(text_tex(word), style) for word in words)
    return styled_tex(text_tex(literal), style)


def segments_tex(segments, item=None):
    return ''.join(segment_tex(segment, item) for segment in segments)


def paragraph_tex(segments, item=None):
    result=[];pending=[]
    for segment in segments:
        latex=segment.get('latex','')
        if latex and (len(latex)>150 or re.search(r'\\begin\{(?:array|aligned|cases|[pbvBV]?matrix)',latex)):
            if pending:result.append(segments_tex(pending,item)+r'\par');pending=[]
            math = display_math_tex({**segment,'style':segment_style(segment,item)})
            result.append(r'\begin{center}\begin{adjustbox}{max width=\linewidth}'+math+r'\end{adjustbox}\end{center}')
        else:pending.append(segment)
    if pending:result.append(segments_tex(pending,item)+r'\par')
    return '\n'.join(result)


def first_equals(latex):
    """Find an equation's top-level relation without rewriting its operands."""
    if r'\begin' in latex or r'\\' in latex or '&' in latex:
        return None
    depth = 0
    for match in re.finditer(r'\\[A-Za-z]+|\\.|.', latex, re.S):
        token = match.group()
        if token in ('{', '(', '['):
            depth += 1
        elif token in ('}', ')', ']'):
            depth -= 1
        elif token == '=' and depth == 0:
            return match.start()
    return None


def source_layout_tex(page, marker, render, column_mode='stacked'):
    items = page['items']
    plan = plan_page(items, page['source_size'], column_mode)

    def alignment(item):
        if item['kind'] != 'math' or {'box', 'highlight'} & set(item.get('style') or {}):
            return None, None
        layout = item['layout']
        if item['latex'].lstrip().startswith(r'\Rightarrow') and 'line_bbox' in layout:
            return layout['line_bbox'][0], 0
        return layout.get('equals_x'), first_equals(item['latex'])

    def column_tex(entries, width):
        output = []
        position = 0
        while position < len(entries):
            entry = entries[position]
            index = entry['index']
            item = items[index]
            box = item_box(item)
            indent, centered = entry['indent'], entry['centered']
            group = [index]
            anchor, split = alignment(item)
            if anchor is not None and split is not None:
                for candidate in entries[position + 1:]:
                    other = items[candidate['index']]
                    other_anchor, other_split = alignment(other)
                    if (other_anchor is None or other_split is None
                            or abs(anchor - other_anchor) > width * .025
                            or (split == 0) != (other_split == 0)):
                        break
                    group.append(candidate['index'])
            if len(group) > 1:
                equations = []
                for member in group:
                    latex = items[member]['latex']
                    _, split = alignment(items[member])
                    color = math_color(items[member])
                    # Each aligned cell has its own TeX group. A declaration
                    # keeps the relation's math spacing and resets at the cell end.
                    tint = ink_command(color)
                    equations.append(marker(member, math=True) + '\n' + tint + latex[:split] + '&' + tint + latex[split:])
                body = r'\begin{adjustbox}{max width=\linewidth}$\displaystyle\begin{aligned}' + (
                    ' \\\\ \n'.join(equations)) + r'\end{aligned}$\end{adjustbox}\par'
            else:
                width_fraction = min(1, (box[2] - box[0]) / max(1, width * (1 - indent)))
                body = marker(index) + '\n' + render(item, positioned=True, figure_width=width_fraction)
            if centered:
                output.append(r'{\centering ' + body + r'\par}')
            elif indent >= .025:
                output.append(r'\noindent\hspace*{' + f'{indent:.4f}' + r'\linewidth}%' + '\n' +
                              r'\begin{minipage}[t]{' + f'{1-indent:.4f}' + r'\linewidth}' + '\n' +
                              body + '\n' + r'\end{minipage}\par')
            else:
                output.append(body)
            position += len(group)
        return '\n'.join(output)

    output = []
    for band in plan:
        columns = band['columns']
        if band['mode'] != 'side':
            # A single column, or page columns stacked top to bottom; each is measured from
            # its own left edge, so every part starts at the text margin.
            for number, column in enumerate(columns):
                if number:
                    output.append(r'\par\medskip')
                box = column['box']
                output.append(column_tex(column['entries'], max(1, box[2] - box[0])))
            continue
        gap = min(.045, .12 / (len(columns) - 1))
        total = sum(column['box'][2] - column['box'][0] for column in columns)
        sections = []
        for column in columns:
            box = column['box']
            fraction = (1 - gap * (len(columns) - 1)) * (box[2] - box[0]) / total
            start = r'\begin{minipage}[t]{' + f'{fraction:.6f}' + r'\linewidth}\vspace{0pt}'
            sections.append(start + '\n' + column_tex(column['entries'], box[2] - box[0]) +
                            '\n' + r'\end{minipage}')
        output.append(r'\noindent\begin{adjustbox}{max totalsize={\linewidth}{.88\textheight}}%' + '\n' +
                      (f'%\n\\hspace*{{{gap:.6f}\\linewidth}}%\n').join(sections) +
                      '%\n' + r'\end{adjustbox}\par')
    return output


def arrow_tikz(arrow, names):
    """TikZ overlay drawing of one annotation arrow between two anchored items."""
    tail, head = arrow['layout']['tail'], arrow['layout']['head']
    dx, dy = head[0] - tail[0], head[1] - tail[1]
    start = names[arrow['from']] + ('e' if arrow.get('from_side') == 'end' else 's')
    end = names[arrow['to']] + ('e' if arrow.get('to_side') == 'end' else 's')
    if abs(dy) > abs(dx):
        # Mostly vertical: typeset lines sit closer than handwriting, so the arrow runs in the
        # left margin from one line to the other, bulging outwards.
        down = dy > 0
        source = f'([xshift=-.4em,yshift=.7ex]{start})'
        target = f'([xshift=-.4em,yshift=.7ex]{end})'
        color = ((arrow.get('style') or {}).get('color') or '000000').upper()
        return (r'\definecolor{snarrow}{HTML}{' + color + r'}\draw[->,line width=.7pt,draw=snarrow] ' + source +
                f' to[bend {"right" if down else "left"}=60] ' + target + ';')
    else:
        right = dx > 0
        source = f'([xshift={".3em" if arrow.get("from_side") == "end" else "-.3em"},yshift=.7ex]{start})'
        target = f'([xshift={"-.3em" if right else ".3em"},yshift=.7ex]{end})'
    bend = arrow.get('bend') or 0
    curve = ''
    if arrow.get('shape') == 'curve':
        angle = int(min(45, max(15, 120 * abs(bend)))) if bend else 25
        # Image y grows downwards, so a bulge to the image "left" is a TikZ bend right.
        curve = f'[bend {"right" if bend > 0 else "left"}={angle}]'
    color = ((arrow.get('style') or {}).get('color') or '000000').upper()
    return (r'\definecolor{snarrow}{HTML}{' + color + r'}\draw[->,line width=.7pt,draw=snarrow] ' + source + ' to' + curve + ' ' + target + ';')


def make_tex(content):
    content=upgrade(content)
    arrows_present=any(not a.get('inline') for page in content['pages'] for a in page.get('annotations') or [])
    diagrams_present=any(item['kind']=='diagram' for page in content['pages'] for item in page['items'])
    rows=[PREAMBLE.replace('__NOTES_FONTS__',latex_font_setup()+('\n\\usepackage{tikz}' if arrows_present or diagrams_present else ''))]
    # Items that annotation arrows start or end at get TikZ coordinates at their start and end.
    anchors={}
    emitted=set()
    def coordinate(name):
        emitted.add(name)
        return r'\tikz[remember picture,overlay]\coordinate('+name+');'
    def end_anchor(item):
        name=anchors.get(id(item))
        return coordinate(name+'e') if name else ''
    def table_tex(item):
        cells=item['rows'];n=max((len(r) for r in cells),default=1)
        if item.get('header') is False and n==2:
            return '\n'.join([r'\begin{tabularx}{\linewidth}{@{}l>{\raggedright\arraybackslash}X@{}}\toprule',
                              *[' & '.join(segments_tex(c, item) for c in row)+r' \\' for row in cells],
                              r'\bottomrule\end{tabularx}'])
        result=[r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{'+r'@{\hspace{1.5em}}'.join('l' for _ in range(n))+r'}\toprule']
        for ri,row in enumerate(cells):
            result.append(' & '.join(segments_tex(c, item) for c in row)+r' \\'+(r'\midrule' if ri==0 else ''))
        result.append(r'\bottomrule\end{tabular}\end{adjustbox}')
        return '\n'.join(result)
    def render(item, positioned=False, figure_width=1):
        kind = item['kind']
        if kind == 'heading':
            return r'{\large\bfseries ' + segments_tex(item['segments'], item) + end_anchor(item) + r'\par}'
        if kind == 'margin_note':
            # A side note: small type in its pen colour, at its source position.
            return r'{\footnotesize ' + segments_tex(item['segments'], item) + end_anchor(item) + r'\par}'
        if kind == 'paragraph':
            if item.get('same_row'):
                return r'\begin{adjustbox}{max width=\linewidth}' + segments_tex(item['segments'], item) + r'\end{adjustbox}' + end_anchor(item) + r'\par'
            body = paragraph_tex(item['segments'], item)
            anchor = end_anchor(item)
            if anchor:
                # The end coordinate stays on the paragraph's last line.
                body = body[:-len(r'\par')] + anchor + r'\par' if body.rstrip().endswith(r'\par') else body + anchor
                body = body.rstrip()
            box = (item.get('style') or {}).get('box')
            if box:
                width = max(.3, min(1, figure_width if positioned else 1))
                body = box_tex(r'\begin{minipage}{' + f'{width - .03:.4f}' + r'\linewidth}' + body + r'\end{minipage}', box)
            return body + '\n'
        if kind == 'math':
            math = display_math_tex(item)
            body = r'\begin{adjustbox}{max width=\linewidth}' + math + r'\end{adjustbox}' + end_anchor(item)
        elif kind == 'figure':
            fraction = round(figure_width if positioned else item['width_fraction'], 4)
            body = r'\includegraphics[width=' + str(fraction) + r'\linewidth,height=.8\textheight,keepaspectratio]{' + item['path'] + '}'
        elif kind == 'diagram':
            # A redrawn figure: native TikZ, the size of the crop it replaces.
            fraction = round(figure_width if positioned else item['width_fraction'], 4)
            body = scene_tikz(item['scene'], item['size'], fraction)
        elif kind == 'rule':
            tint = ink_command(math_color(item))
            return r'{\noindent' + tint + r'\rule[.5ex]{\linewidth}{.6pt}\par}'
        elif kind == 'table':
            body = table_tex(item)
            if positioned:
                return r'\par\smallskip\noindent ' + body + r'\par\smallskip'
        else:
            return ''
        return body + r'\par' if positioned else r'\begin{center}' + body + r'\end{center}'

    for pi,page in enumerate(content['pages']):
        if pi:rows.append(r'\clearpage')
        # The web viewer reads this to scroll the PDF to the notes from each photo.
        rows.append(rf'\typeout{{SOURCE_PAGE_{pi}_\thepage}}')
        page_arrows=[a for a in page.get('annotations') or [] if not a.get('inline') and a.get('kind')=='annotation_arrow']
        names={}
        for arrow in page_arrows:
            for index in (arrow['from'],arrow['to']):
                if 0<=index<len(page['items']):
                    names[index]=f'snp{pi}i{index}'
                    anchors[id(page['items'][index])]=names[index]
        def marker(index, math=False):
            start=coordinate(names[index]+'s') if index in names and not math else ''
            return rf'\typeout{{CONTENT_ITEM_{pi}_{index}}}'+start
        def drawings():
            # Only arrows whose four anchors were all placed; drawn on top, taking no space.
            ready=[a for a in page_arrows if a['from'] in names and a['to'] in names and
                   {names[a['from']]+'s',names[a['from']]+'e',names[a['to']]+'s',names[a['to']]+'e'}<=emitted]
            if not ready:return []
            return [r'\nointerlineskip\vbox to 0pt{\hbox{\begin{tikzpicture}[remember picture,overlay]'+
                    ''.join(arrow_tikz(a,names) for a in ready)+r'\end{tikzpicture}}\vss}']
        if page.get('source_size') and all('layout' in item for item in page['items']):
            rows.extend(source_layout_tex(page, marker, render, content.get('column_mode', 'stacked')))
            rows.extend(drawings())
            continue
        paired=set()
        for ii,item in enumerate(page['items']):
            if ii in paired:continue
            rows.append(r'\typeout{CONTENT_ITEM_'+str(pi)+'_'+str(ii)+'}')
            if item['kind']=='figure' and ii+1<len(page['items']) and page['items'][ii+1]['kind']=='table':
                rows.append(r'\noindent\begin{minipage}[t]{.56\linewidth}\vspace{0pt}\includegraphics[width=\linewidth]{'+item['path']+r'}\end{minipage}\hfill\begin{minipage}[t]{.42\linewidth}\vspace{0pt}')
                rows.append(r'\typeout{CONTENT_ITEM_'+str(pi)+'_'+str(ii+1)+'}')
                rows.append(table_tex(page['items'][ii+1])+r'\end{minipage}\par')
                paired.add(ii+1);continue
            rows.append(marker(ii)[len(r'\typeout{CONTENT_ITEM_'+str(pi)+'_'+str(ii)+'}'):]+render(item))
        rows.extend(drawings())
    rows.append(r'\end{document}')
    return '\n'.join(rows)


SCRIPT=r'(?:\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z0-9])'


def double_scripts(latex):
    """Group a base and its first script when the VLM writes x_1_2 or x^a^b."""
    previous=None
    while previous!=latex:
        previous=latex
        latex=re.sub(r'((?:\\[A-Za-z]+|[A-Za-z0-9]|\{[^{}]*\})(?:\s*([_^])\s*'+SCRIPT+r'))(\s*)\2',
                     lambda m:'{'+m.group(1)+'}'+m.group(3)+m.group(2),latex,count=1)
    return latex


def compile_content(content,out):
    out=Path(out).resolve();tex=out/'content.tex'
    upgraded=upgrade(content)
    if upgraded is not content:
        content.clear();content.update(upgraded)
    # Persist costly transcription even if TeX is missing or compilation fails.
    out.mkdir(parents=True,exist_ok=True)
    (out/'content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    tex.write_text(make_tex(content),encoding='utf-8')
    from export.tex_support import check_tex_environment
    engine=check_tex_environment()
    records=json.loads((out/'formulas.json').read_text(encoding='utf-8')) if (out/'formulas.json').exists() else []
    changes=[];failed_math=set()
    def repair(latex):
        failed_math.add(latex)
        record=next((r for r in records if r['latex']==latex),None)
        if record:
            for candidate in record['candidates']:
                alternative=clean_math(candidate['latex'])
                if alternative not in failed_math and math_risk(alternative)<100:return alternative
            hint=record['hint']
            if hint:
                fallback=math_text(hint)
                if math_risk(fallback)<100 and fallback!=latex:return fallback
        scripted=double_scripts(latex)
        if scripted!=latex and scripted not in failed_math:return scripted
        # Automatic syntax repair retains recognized glyphs without falling back to a bitmap.
        plain=re.sub(r'\\(?:begin|end)\{[^{}]*\}(?:\{[lcr| ]+\})?', '',latex)
        plain=plain.replace('&',r'\;').replace(r'\\',r'\quad ')
        return plain if math_risk(plain)<100 and plain not in failed_math else r'\text{'+text_tex(re.sub(r'\\[A-Za-z]+','',latex).replace('{','').replace('}',''))+'}'
    # TikZ overlay arrows read their anchor positions from the previous run's .aux file.
    passes=2 if any(not a.get('inline') for page in content['pages'] for a in page.get('annotations') or []) else 1
    done=0
    for attempt in range(20+passes):
        tex.write_text(make_tex(content),encoding='utf-8')
        result=subprocess.run([engine,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error',
            '-output-directory='+str(out),str(tex)],cwd=out,capture_output=True,text=True,timeout=90, encoding='utf-8', errors='replace')
        (out/'compile.log').write_text(result.stdout+'\n'+result.stderr, encoding='utf-8')
        if result.returncode==0:
            done+=1
            if done>=passes:break
            continue
        markers=re.findall(r'CONTENT_ITEM_(\d+)_(\d+)',result.stdout)
        if not markers:raise RuntimeError('LaTeX environment failed; see '+str(out/'compile.log'))
        pi,ii=map(int,markers[-1]);item=content['pages'][pi]['items'][ii]
        def fix(segment):
            if 'latex' in segment:
                segment.pop('ink_row_colors', None);segment.pop('row_colors', None)
                before=segment['latex'];segment['latex']=repair(before);changes.append({'before':before,'after':segment['latex']})
        if item['kind']=='math':fix(item)
        elif item['kind'] in {'paragraph','heading'}:
            for segment in item['segments']:fix(segment)
        elif item['kind']=='table':
            for row in item['rows']:
                for cell in row:
                    for segment in cell:fix(segment)
        else:raise RuntimeError('Non-formula LaTeX failure; see '+str(out/'compile.log'))
    else:raise RuntimeError('Automatic LaTeX repair exhausted; see '+str(out/'compile.log'))
    (out/'content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2), encoding='utf-8')
    (out/'notes.md').write_text(make_markdown(content), encoding='utf-8')
    shutil.copy2(out/'content.pdf',out/'notes.pdf')
    diagnostics={'compile_repairs':changes,'human_action_required':False}
    try:
        from export.docx_content import make_docx
        diagnostics['docx']=make_docx(content,out)
    except Exception as error:  # Word export must never cost the PDF.
        (out/'notes.docx').unlink(missing_ok=True)
        diagnostics['docx']={'error':f'{type(error).__name__}: {error}'}
    (out/'automatic_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2), encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'sample_run_latex')
    p.add_argument('--compile-only',action='store_true',help='Recompile saved content.json (default)')
    args=p.parse_args()
    content=json.loads((args.output/'content.json').read_text(encoding='utf-8'))
    compile_content(content,args.output)
    print('Created',args.output/'notes.pdf')


if __name__=='__main__':main()
