"""Exports of a redrawn figure scene (``recognition/diagrams.py``): TikZ, SVG and PNG.

A scene is in the figure crop's pixel coordinates (``size`` = crop width, height; y down).
Elements: ``cells`` (a box split into fields with text), ``text``, ``arrow`` (straight,
optionally ``double`` or coloured), ``closed_curve`` (smooth closed spline through its
points) and ``patch`` (hand-written ink kept as a small transparent image at ``path``).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ['/System/Library/Fonts/Supplemental/Arial.ttf', '/Library/Fonts/Arial.ttf',
         '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
INK = '222222'


def rgb(hex_colour):
    hex_colour = (hex_colour or INK).lstrip('#')
    return tuple(int(hex_colour[i:i + 2], 16) for i in (0, 2, 4))


def catmull_rom(points, samples=12):
    """Closed smooth curve through ``points`` (the same spline TikZ ``smooth cycle`` draws)."""
    p = np.asarray(points, float)
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        for t in np.linspace(0, 1, samples, endpoint=False):
            out.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                             + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)


def cell_text_size(element):
    return .45 * (element['bbox'][3] - element['bbox'][1])


# ----------------------------------------------------------------------------- TikZ
def tex_escape(text):
    table = {'\\': r'\textbackslash{}', '#': r'\#', '$': r'\$', '%': r'\%', '&': r'\&', '_': r'\_',
             '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(table.get(c, c) for c in text)


def tikz_colour(hex_colour):
    r, g, b = rgb(hex_colour)
    return '{rgb,255:red,%d;green,%d;blue,%d}' % (r, g, b)


def scene_tikz(scene, size, width_fraction):
    """A ``tikzpicture`` ``width_fraction`` of the line wide."""
    width, height = size
    k = width_fraction / max(1, width)
    unit = round(k, 6)

    def pt(p):
        return '(%.1f,%.1f)' % (p[0], p[1])

    lines = [r'\begin{tikzpicture}[x=%s\linewidth,y=-%s\linewidth,line width=.7pt,line cap=round,line join=round,>=stealth]'
             % (unit, unit),
             # Fix the picture's extent to the crop so it lines up with the raster it replaces.
             r'\path[use as bounding box] (0,0) rectangle (%d,%d);' % (width, height)]
    for element in scene['elements']:
        kind = element['type']
        colour = 'draw=' + tikz_colour(element.get('color'))
        if kind == 'cells':
            x1, y1, x2, y2 = element['bbox']
            lines.append(r'\draw[%s] %s rectangle %s;' % (colour, pt((x1, y1)), pt((x2, y2))))
            for cell in element['cells'][1:]:
                lines.append(r'\draw[%s] %s -- %s;' % (colour, pt((cell['x1'], y1)), pt((cell['x1'], y2))))
            for cell in element['cells']:
                if cell['text']:
                    lines.append(r'\node[inner sep=0] at %s {\sffamily %s};'
                                 % (pt(((cell['x1'] + cell['x2']) / 2, (y1 + y2) / 2)), tex_escape(cell['text'])))
        elif kind == 'text':
            lines.append(r'\node[inner sep=0] at %s {\sffamily %s};' % (pt(element['at']), tex_escape(element['text'])))
        elif kind == 'arrow':
            style = ['->', colour]
            if element.get('double'):
                style = ['-implies', 'double', 'double distance=1.6pt', colour]
            lines.append(r'\draw[%s] %s -- %s;' % (','.join(style), pt(element['from']), pt(element['to'])))
        elif kind == 'closed_curve':
            coordinates = ' '.join(pt(p) for p in element['points'])
            lines.append(r'\draw[%s] plot[smooth cycle,tension=.6] coordinates {%s};' % (colour, coordinates))
        elif kind == 'patch' and element.get('path'):
            x1, y1, x2, y2 = element['bbox']
            lines.append(r'\node[anchor=north west,inner sep=0] at %s {\includegraphics[width=%.4f\linewidth]{%s}};'
                         % (pt((x1, y1)), (x2 - x1) * k, element['path']))
    lines.append(r'\end{tikzpicture}')
    return '\n'.join(lines)


# ----------------------------------------------------------------------------- SVG
def xml_escape(text):
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('"', '&quot;')


def scene_svg(scene, size, stroke=2.0):
    width, height = size
    colours = sorted({element.get('color') or INK for element in scene['elements'] if element['type'] == 'arrow'})
    defs = ''.join('<marker id="head%s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
                   'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#%s"/></marker>' % (c, c) for c in colours)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             'viewBox="0 0 %d %d" width="%d" height="%d"><defs>%s</defs>' % (width, height, width, height, defs),
             '<g fill="none" stroke-width="%.1f" stroke-linecap="round" stroke-linejoin="round" '
             'font-family="Helvetica, Arial, sans-serif">' % stroke]
    for element in scene['elements']:
        kind = element['type']
        colour = '#' + (element.get('color') or INK)
        if kind == 'cells':
            x1, y1, x2, y2 = element['bbox']
            parts.append('<rect x="%d" y="%d" width="%d" height="%d" stroke="%s"/>' % (x1, y1, x2 - x1, y2 - y1, colour))
            for cell in element['cells'][1:]:
                parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s"/>' % (cell['x1'], y1, cell['x1'], y2, colour))
            for cell in element['cells']:
                if cell['text']:
                    parts.append('<text x="%.1f" y="%.1f" font-size="%.1f" fill="%s" stroke="none" text-anchor="middle" '
                                 'dominant-baseline="central">%s</text>'
                                 % ((cell['x1'] + cell['x2']) / 2, (y1 + y2) / 2, cell_text_size(element), colour,
                                    xml_escape(cell['text'])))
        elif kind == 'text':
            parts.append('<text x="%.1f" y="%.1f" font-size="%.1f" fill="%s" stroke="none" text-anchor="middle" '
                         'dominant-baseline="central">%s</text>'
                         % (element['at'][0], element['at'][1], element.get('size', 16), colour, xml_escape(element['text'])))
        elif kind == 'arrow':
            (x1, y1), (x2, y2) = element['from'], element['to']
            width_ = stroke * (2.5 if element.get('double') else 1)
            parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%.1f" marker-end="url(#head%s)"/>'
                         % (x1, y1, x2, y2, colour, width_, element.get('color') or INK))
        elif kind == 'closed_curve':
            curve = catmull_rom(element['points'])
            parts.append('<path d="M%s Z" stroke="%s"/>' % (' L'.join('%.1f,%.1f' % tuple(p) for p in curve), colour))
        elif kind == 'patch' and element.get('path'):
            x1, y1, x2, y2 = element['bbox']
            parts.append('<image x="%d" y="%d" width="%d" height="%d" href="%s"/>'
                         % (x1, y1, x2 - x1, y2 - y1, xml_escape(Path(element['path']).name)))
    parts.append('</g></svg>')
    return ''.join(parts)


# ----------------------------------------------------------------------------- PNG
def font(size):
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, max(6, int(size)))
    return ImageFont.load_default()


def arrow_head(draw, tail, head, length, colour):
    angle = math.atan2(head[1] - tail[1], head[0] - tail[0])
    left = (head[0] - length * math.cos(angle - .4), head[1] - length * math.sin(angle - .4))
    right = (head[0] - length * math.cos(angle + .4), head[1] - length * math.sin(angle + .4))
    draw.polygon([tuple(head), left, right], fill=colour)


def scene_png(scene, size, out_root, scale=4, stroke=2.0):
    """RGBA image of the scene at ``scale``× the crop size (for Word and Markdown)."""
    width, height = size
    image = Image.new('RGBA', (width * scale, height * scale), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    line = max(1, int(round(stroke * scale * .8)))

    def s(p):
        return (p[0] * scale, p[1] * scale)

    for element in scene['elements']:
        kind = element['type']
        colour = rgb(element.get('color')) + (255,)
        if kind == 'cells':
            x1, y1, x2, y2 = element['bbox']
            draw.rectangle([s((x1, y1)), s((x2, y2))], outline=colour, width=line)
            for cell in element['cells'][1:]:
                draw.line([s((cell['x1'], y1)), s((cell['x1'], y2))], fill=colour, width=line)
            face = font(cell_text_size(element) * scale)
            for cell in element['cells']:
                if cell['text']:
                    draw.text(s(((cell['x1'] + cell['x2']) / 2, (y1 + y2) / 2)), cell['text'], fill=colour, font=face, anchor='mm')
        elif kind == 'text':
            draw.text(s(element['at']), element['text'], fill=colour, font=font(element.get('size', 16) * scale), anchor='mm')
        elif kind == 'arrow':
            tail, head = s(element['from']), s(element['to'])
            if element.get('double'):
                dx, dy = head[0] - tail[0], head[1] - tail[1]
                norm = max(1e-6, math.hypot(dx, dy))
                off = (-dy / norm * line * 1.5, dx / norm * line * 1.5)
                for sign in (1, -1):
                    draw.line([(tail[0] + sign * off[0], tail[1] + sign * off[1]),
                               (head[0] + sign * off[0] - dx / norm * line * 4, head[1] + sign * off[1] - dy / norm * line * 4)],
                              fill=colour, width=line)
            else:
                draw.line([tail, head], fill=colour, width=line)
            arrow_head(draw, tail, head, line * 5, colour)
        elif kind == 'closed_curve':
            curve = [s(p) for p in catmull_rom(element['points'])]
            draw.line(curve + curve[:1], fill=colour, width=line, joint='curve')
        elif kind == 'patch' and element.get('path'):
            x1, y1, x2, y2 = element['bbox']
            with Image.open(Path(out_root) / element['path']) as patch:
                patch = patch.convert('RGBA').resize(((x2 - x1) * scale, (y2 - y1) * scale), Image.LANCZOS)
                image.alpha_composite(patch, (x1 * scale, y1 * scale))
    background = Image.new('RGBA', image.size, (255, 255, 255, 255))
    background.alpha_composite(image)
    return background.convert('RGB')
