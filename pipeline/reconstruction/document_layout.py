"""Carry source geometry into the editable document and find reading groups."""
import re
from collections.abc import Sequence


def enclosing_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def comparable(text):
    return ''.join(char for char in text.casefold() if char.isalnum() or char == '=')


def aligned_parts(latex):
    """Expose simple display rows without splitting nested matrices or text groups."""
    match = re.fullmatch(r'(\s*\\begin\{(aligned|gathered)\})(.*)(\\end\{\2\}\s*)', latex, re.S)
    if not match or r'\begin' in match[3] or re.search(r'\\\\\s*\[', match[3]):
        return None
    rows = match[3].split(r'\\')
    if len(rows) < 2 or not all(row.strip() and row.count('{') == row.count('}') for row in rows):
        return None
    return match[1], rows, match[4]


def paired_table_rows(items, region, ocr_lines):
    """Recover two-column tables flattened to one transcription line per row."""
    if len(items) < 2 or any(item['kind'] != 'paragraph' or len(item['segments']) != 1
                            or 'text' not in item['segments'][0] for item in items):
        return []
    box = region['source_bbox']
    middle = (box[0] + box[2]) / 2
    left, right = [], []
    for line in ocr_lines:
        x1, y1, x2, y2 = line['bbox']
        if overlap(box, line['bbox']) < .55 * max(1, (x2 - x1) * (y2 - y1)):
            continue
        if x2 < middle:
            left.append(line)
        elif (x1 + x2) / 2 > middle:
            right.append(line)
    if len(left) != len(items) or len(right) != len(items):
        return []
    left.sort(key=lambda line: line['bbox'][1])
    right.sort(key=lambda line: line['bbox'][1])
    rows = []
    for item, label, value in zip(items, left, right):
        a, b = label['bbox'], value['bbox']
        if min(a[3], b[3]) <= max(a[1], b[1]):
            return []
        text = item['segments'][0]['text']
        splits = [match.end() for match in re.finditer(r'\S+(?=\s)', text)
                  if comparable(text[:match.end()]) == comparable(label['text'])]
        if len(splits) != 1:
            return []
        split = splits[0]
        rows.append([text[:split].strip(), text[split:].strip()])
    return rows


def describe_items(items, region, ocr_lines):
    """Use OCR as a placement hint while keeping the VLM transcription intact."""
    box = region['source_bbox']
    lines = sorted(
        (line for line in ocr_lines if overlap(box, line['bbox']) >=
         .55 * max(1, (line['bbox'][2] - line['bbox'][0]) * (line['bbox'][3] - line['bbox'][1]))),
        key=lambda line: (line['bbox'][1], line['bbox'][0]),
    )
    labels = [comparable(line['text']) for line in lines]
    next_line = 0
    for item in items:
        item['layout'] = {'region': region['id'], 'bbox': box}
        if region.get('role'):
            item['layout']['role'] = region['role']
        if item['kind'] == 'math':
            wanted = comparable(re.sub(r'\\[A-Za-z]+', '', item['latex']))
        else:
            wanted = comparable(''.join(s.get('text', '') for s in item.get('segments', [])))
        if len(wanted) < (2 if wanted.startswith('=') else 3):
            continue
        matches = [i for i in range(next_line, len(lines)) if labels[i] == wanted or
                   (len(wanted) >= 8 and wanted in labels[i])]
        if len(matches) != 1:
            continue
        index = matches[0]
        line = lines[index]
        next_line = index + 1
        item['layout']['line_bbox'] = line['bbox']
        if item['kind'] == 'math':
            equals = None
            for word in line.get('words', []):
                offset = word['text'].find('=')
                if offset >= 0:
                    x1, _, x2, _ = word['bbox']
                    equals = x1 + (x2 - x1) * offset / len(word['text'])
                    break
            if equals is None and line['text'].lstrip().startswith('='):
                equals = line['bbox'][0]
            if equals is not None:
                item['layout']['equals_x'] = equals


def whitespace_splits(groups, axis, minimum):
    ordered = sorted(groups, key=lambda g: g[0][axis])
    end = ordered[0][0][axis + 2]
    for i, (box, _) in enumerate(ordered[1:], 1):
        gap = box[axis] - end
        if gap >= minimum:
            yield gap, ordered[:i], ordered[i:]
        end = max(end, box[axis + 2])


def join_source_rows(items, page_width):
    """Join consecutive text and math fragments supported by a shared source baseline."""
    output = []
    for item in items:
        previous = output[-1] if output else None
        if previous is None or previous['kind'] not in {'paragraph', 'math'} or item['kind'] not in {'paragraph', 'math'}:
            output.append(item)
            continue
        left, right = previous['layout'], item['layout']
        a, b = left.get('line_bbox', left['bbox']), right.get('line_bbox', right['bbox'])
        height = min(a[3] - a[1], b[3] - b[1])
        common = min(a[3], b[3]) - max(a[1], b[1])
        if (left['region'] != right['region'] and previous.get('same_row') and item['kind'] == 'math'
                and overlap(a, b) > .9 * (b[2] - b[0]) * (b[3] - b[1])):
            formula = comparable(item['latex'])
            if len(formula) >= 3 and any(formula in comparable(s.get('text', ''))
                                         for s in previous['segments']):
                continue
        # Only source lines can be joined (a measured line, or a one-line region): a tall
        # region box spans a whole column, so two columns "share a baseline".  Page columns
        # are never joined.
        measured = all('line_bbox' in side or box[3] - box[1] < .12 * page_width
                       for side, box in ((left, a), (right, b)))
        columns = 'column' in (left.get('role'), right.get('role'))
        if (measured and not columns and left['region'] != right['region']
                and 0 <= b[0] - a[2] <= min(.06 * page_width, height)
                and common >= .7 * height and abs(a[1] + a[3] - b[1] - b[3]) <= .8 * height):
            segments = []
            for fragment in (previous, item):
                if segments:
                    segments.append({'text': ' '})
                if fragment['kind'] == 'paragraph':
                    segments.extend(fragment['segments'])
                else:
                    segments.append({key: fragment[key] for key in ('latex', 'ink_color', 'highlight', 'style') if key in fragment})
            box = enclosing_box([a, b])
            output[-1] = {'kind': 'paragraph', 'segments': segments, 'same_row': True,
                          'layout': {'region': left['region'] + '+' + right['region'], 'bbox': box, 'line_bbox': box}}
        else:
            output.append(item)
    return output


def layout_bands(items: Sequence, page_width):
    """Return top-to-bottom bands, each with one or more left-to-right columns."""
    regions = {}
    for index, item in enumerate(items):
        layout = item['layout']
        _, indices = regions.setdefault(layout['region'], (layout['bbox'], []))
        indices.append(index)

    def span(groups):
        return enclosing_box([box for box, _ in groups])

    def share_height(left, right):
        a, b = span(left), span(right)
        return min(a[3], b[3]) - max(a[1], b[1]) >= .2 * min(a[3] - a[1], b[3] - b[1])

    def column(groups):
        # Regions stay contiguous, in order of their tops.  A single-item region (a figure,
        # a one-line formula) lying between two measured lines of a taller region is placed
        # between those lines instead of after the whole region.
        groups = sorted(groups, key=lambda g: (g[0][1], g[0][0]))
        # A label written left of its line ("2)" beside an equation) is read first, even when
        # its box starts a little lower.
        for k in range(len(groups) - 1):
            (a, _), (b, _) = groups[k], groups[k + 1]
            if (b[2] <= a[0] + 4 and b[2] - b[0] <= .35 * (a[2] - a[0]) and b[3] - b[1] <= 1.2 * (a[3] - a[1])
                    and min(a[3], b[3]) - max(a[1], b[1]) >= .5 * (b[3] - b[1])):
                groups[k], groups[k + 1] = groups[k + 1], groups[k]
        ordered = [list(indices) for _, indices in groups]
        boxes = {id(indices): box for (box, _), indices in zip(groups, ordered)}
        for single in [indices for indices in ordered if len(indices) == 1]:
            box = boxes[id(single)]
            for host in ordered:
                if host is single or len(host) < 2:
                    continue
                lines = [items[i]['layout'].get('line_bbox') for i in host]
                if not all(lines) or not (lines[0][1] < box[1] < lines[-1][3]):
                    continue
                # Only content in the host's own flow: a region beside it is a separate column.
                flow = enclosing_box(lines)
                if min(box[2], flow[2]) - max(box[0], flow[0]) < .5 * (box[2] - box[0]):
                    continue
                position = next((k for k, line in enumerate(lines) if (line[1] + line[3]) / 2 > box[1]), None)
                if position:
                    host.insert(position, single[0])
                    ordered.remove(single)
                    break
        return span(groups), [index for indices in ordered for index in indices]

    def page_column(groups):
        return any(items[indices[0]]['layout'].get('role') == 'column' for _, indices in groups)

    def board_halves(groups):
        # Two halves of a board (G | D), each several regions wide and tall: a real column
        # split even where loose crops leave no measurable gutter between them.
        whole = span(groups)
        for gap, left, right in whitespace_splits(groups, 0, -page_width * .005):
            a, b = span(left), span(right)
            if (len(left) >= 2 and len(right) >= 2
                    and min(a[2] - a[0], b[2] - b[0]) >= .3 * (whole[2] - whole[0])
                    and min(a[3] - a[1], b[3] - b[1]) >= .5 * (whole[3] - whole[1])):
                return gap, left, right
        return None

    def columns(groups):
        # Recognition already found whole-page columns (a two-panel whiteboard); their
        # gutter can be narrow, so the detector's decision stands.
        splits = [(gap, left, right) for gap, left, right in whitespace_splits(groups, 0, page_width * .005)
                  if share_height(left, right) and (gap >= page_width * .035 or (page_column(left) and page_column(right)) or any(
                      items[i]['kind'] == 'table' for _, indices in left + right for i in indices))]
        halves = board_halves(groups) if len(groups) >= 4 else None
        if halves:
            splits.append(halves)
        if not splits:
            return [column(groups)]
        _, left, right = max(splits, key=lambda split: split[0])
        return columns(left) + columns(right)

    def bands(groups):
        splits = list(whitespace_splits(groups, 1, page_width * .008))
        heading_splits = [split for split in splits
                          if all(items[i]['kind'] == 'heading' for _, indices in split[1] for i in indices)]
        if heading_splits:
            _, top, bottom = max(heading_splits, key=lambda split: len(split[1]))
            return [[column(top)]] + bands(bottom)
        side_by_side = columns(groups)
        if len(side_by_side) > 1:
            return [side_by_side]
        # A title row written across both halves of a board hides their gutter.
        for _, top, bottom in list(whitespace_splits(groups, 1, 0))[:2]:
            if len(bottom) >= 4 and board_halves(bottom):
                return bands(top) + [columns(bottom)]
        if splits:
            _, top, bottom = max(splits, key=lambda split: split[0])
            return bands(top) + bands(bottom)
        return [side_by_side]

    return bands(list(regions.values())) if regions else []


def source_rows(box, ocr_lines):
    """OCR lines inside a region, grouped into visual rows (top to bottom).

    Rows are seeded by text lines and matched by vertical centre, not by box overlap:
    tilted handwriting gives tall boxes that overlap the next line.  Short fragments
    (exponents, single digits) join the row whose centre is nearest.
    """
    lines = [line for line in ocr_lines if overlap(box, line['bbox']) >=
             .55 * max(1, (line['bbox'][2] - line['bbox'][0]) * (line['bbox'][3] - line['bbox'][1]))]
    centre = lambda b: (b[1] + b[3]) / 2
    height = lambda b: max(1, b[3] - b[1])
    rows = []
    for long_pass in (True, False):
        for line in sorted(lines, key=lambda line: centre(line['bbox'])):
            text_line = len(line['text'].strip()) > 3
            if text_line != long_pass:
                continue
            b = line['bbox']
            candidates = [row for row in rows if abs(centre(b) - row['centre']) < .45 * min(height(b), row['height'])]
            if not candidates and not text_line:
                candidates = [row for row in rows if row['bbox'][1] <= centre(b) <= row['bbox'][3]]
            if candidates:
                row = min(candidates, key=lambda row: abs(centre(b) - row['centre']))
                row['lines'].append(line)
                row['bbox'] = enclosing_box([row['bbox'], b])
            else:
                rows.append({'bbox': list(b), 'lines': [line], 'centre': centre(b), 'height': height(b)})
    for row in rows:
        row['lines'].sort(key=lambda line: line['bbox'][0])
        row['text'] = ' '.join(line['text'] for line in row['lines'])
    rows.sort(key=lambda row: (row['centre'], row['bbox'][0]))
    return rows


def _latex_letters(latex):
    return comparable(re.sub(r'\\[A-Za-z]+', '', latex))


def split_source_rows(items, region, ocr_lines):
    """Split transcribed paragraphs at source line breaks measured by OCR.

    The VLM often joins two handwritten lines into one paragraph.  Each OCR row's start is
    located in the transcription by sequence alignment; a paragraph is split there when the
    boundary falls on whitespace or between segments (never inside a formula).  Every
    resulting item receives the row box as its ``line_bbox``.
    """
    from difflib import SequenceMatcher
    rows = source_rows(region['source_bbox'], ocr_lines)
    if len(rows) < 2 or not items:
        return items
    # Flatten the transcription to comparable characters with a map back to (item, segment, offset).
    flat, where = [], []
    for item_index, item in enumerate(items):
        if item['kind'] in ('paragraph', 'heading'):
            for segment_index, segment in enumerate(item['segments']):
                if 'text' in segment:
                    for offset, char in enumerate(segment['text']):
                        key = comparable(char)
                        if key:
                            flat.append(key)
                            where.append((item_index, segment_index, offset))
                else:
                    for k, char in enumerate(_latex_letters(segment['latex'])):
                        flat.append(char)
                        where.append((item_index, segment_index, ('latex', k)))
        elif item['kind'] == 'math':
            for k, char in enumerate(_latex_letters(item['latex'])):
                flat.append(char)
                where.append((item_index, None, ('latex', k)))
    row_text, row_starts = [], []
    for row in rows:
        row_starts.append(len(row_text))
        row_text.extend(comparable(row['text']))
    if len(flat) < 4 or len(row_text) < 4:
        return items
    matcher = SequenceMatcher(None, flat, row_text, autojunk=False)
    if matcher.ratio() < .6:
        return items
    blocks = matcher.get_matching_blocks()

    def locate(position):
        for block in blocks:
            if block.b <= position < block.b + block.size:
                return block.a + position - block.b
        following = [block for block in blocks if block.b > position and block.size]
        return following[0].a if following else None

    starts = [locate(start) for start in row_starts]
    # Rows mapped to transcription positions; drop rows whose start cannot be located.
    owner = {}
    cuts = {}
    for row_index, position in enumerate(starts):
        if position is None or position >= len(where):
            continue
        item_index, segment_index, offset = where[position]
        owner.setdefault(item_index, []).append(row_index)
        first = next(i for i, w in enumerate(where) if w[0] == item_index)
        if position == first or items[item_index]['kind'] not in ('paragraph', 'heading'):
            continue
        # A line break returns to the left below the previous row; a row that starts to the
        # right of it (a tall fraction on the same line) continues the line.
        previous = rows[row_index - 1]['bbox'] if row_index else None
        current = rows[row_index]['bbox']
        if previous is None or current[0] >= previous[2] - .1 * (previous[2] - previous[0]) or current[1] < (previous[1] + previous[3]) / 2:
            continue
        cuts.setdefault(item_index, []).append((position, row_index))
    result = []
    for item_index, item in enumerate(items):
        assigned = owner.get(item_index, [])
        pieces = [(item, assigned)]
        if item_index in cuts:
            pieces = _cut(item, [(where[p][1], where[p][2], r) for p, r in cuts[item_index]], assigned) or pieces
        for piece, row_indices in pieces:
            if row_indices and 'line_bbox' not in piece['layout']:
                piece['layout']['line_bbox'] = enclosing_box([rows[r]['bbox'] for r in row_indices])
            result.append(piece)
    return result


def _cut(item, cuts, assigned):
    """Cut one paragraph where source rows start; return [(item, rows)] or None.

    ``cuts`` holds (segment index, offset, row index); the offset is a character offset in
    a text segment, or ('latex', k) for the k-th letter of a formula, which only permits a
    cut directly before that formula.
    """
    segments = item['segments']
    points = {}
    for segment_index, offset, row_index in cuts:
        if isinstance(offset, tuple):
            if offset[1] != 0 or segment_index == 0:
                continue
            point = (segment_index, 0)
        else:
            text = segments[segment_index]['text']
            position = offset
            while position > 0 and not text[position - 1].isspace() and offset - position < 3:
                position -= 1
            if position > 0 and not text[position - 1].isspace():
                continue
            if position == 0 and segment_index == 0:
                continue
            point = (segment_index, position)
        points.setdefault(point, row_index)
    if not points:
        return None
    pieces, current = [], []
    for segment_index, segment in enumerate(segments):
        if 'text' not in segment:
            if (segment_index, 0) in points:
                pieces.append(current)
                current = []
            current.append(dict(segment))
            continue
        text, last = segment['text'], 0
        for offset in sorted(o for s, o in points if s == segment_index):
            if offset:
                current.append(dict(segment, text=text[last:offset]))
            pieces.append(current)
            current = []
            last = offset
        current.append(dict(segment, text=text[last:]))
    pieces.append(current)
    cleaned = []
    for piece in pieces:
        piece = [s for s in piece if 'latex' in s or s.get('text')]
        if piece and 'text' in piece[0]:
            piece[0] = dict(piece[0], text=piece[0]['text'].lstrip())
        if piece and 'text' in piece[-1]:
            piece[-1] = dict(piece[-1], text=piece[-1]['text'].rstrip())
        cleaned.append([s for s in piece if 'latex' in s or s.get('text')])
    letters = lambda piece: comparable(''.join(s['text'] if 'text' in s else _latex_letters(s['latex']) for s in piece))
    if len(cleaned) != len(points) + 1 or any(len(letters(piece)) < 2 for piece in cleaned):
        return None
    starts = [min(assigned) if assigned else None] + [points[p] for p in sorted(points)]
    result = []
    for number, piece in enumerate(cleaned):
        first = starts[number]
        following = starts[number + 1] if number + 1 < len(starts) else None
        rows = [r for r in assigned if first is not None and r >= first and (following is None or r < following)]
        layout = {k: v for k, v in item['layout'].items() if k not in ('line_bbox', 'equals_x')}
        result.append(({**{k: v for k, v in item.items() if k not in ('segments', 'layout')},
                        'segments': piece, 'layout': layout}, rows))
    return result


def item_box(item):
    layout = item['layout']
    return layout.get('line_bbox', layout['bbox'])


def plan_page(items, source_size, column_mode='stacked'):
    """Shared placement plan for every exporter.

    Returns bands top to bottom.  A band has ``mode`` 'single', 'side' (columns rendered
    next to each other) or 'stack' (whole page columns rendered one after another, each
    left-aligned to the text margin), and ``columns``: dicts with ``box`` and ``entries``.
    An entry has the item ``index``, its ``indent`` as a fraction of the column width and
    whether it is ``centered``.
    """
    width, height = source_size
    bands = layout_bands(items, width)
    page_box = enclosing_box([box for band in bands for box, _ in band]) if bands else [0, 0, width, height]
    planned = []
    for band in bands:
        boxes = [box for box, _ in band]
        major = (len(band) > 1 and all(box[2] - box[0] >= .22 * width for box in boxes)
                 and max(box[3] for box in boxes) - min(box[1] for box in boxes) >= .25 * height)
        mode = 'single' if len(band) == 1 else ('stack' if major and column_mode != 'side-by-side' else 'side')
        columns = []
        for box, indices in band:
            # A single band column is measured against the page's text block; a stacked
            # column against its own left edge, so both page columns start at the margin.
            left, right = (page_box[0], page_box[2]) if mode == 'single' else (box[0], box[2])
            columns.append({'box': box, 'entries': column_entries(items, indices, left, max(1, right - left))})
        planned.append({'mode': mode, 'columns': columns})
    return planned


def column_entries(items, indices, left, width):
    entries = []
    for index in indices:
        item = items[index]
        box = item_box(item)
        # Content to the left on the same rows (a figure, a margin note) explains the offset;
        # exported in reading order it is no longer there, so the indentation is measured from it.
        obstacles = [item_box(items[other])[2] for other in indices if other != index
                     and items[other]['layout']['region'] != item['layout']['region']
                     and item_box(items[other])[2] <= box[0] + 2
                     and min(box[3], item_box(items[other])[3]) - max(box[1], item_box(items[other])[1])
                     >= .2 * (box[3] - box[1])]
        start = max([left] + obstacles)
        indent = max(0, min(.45, (box[0] - start) / width))
        centre = (box[0] + box[2]) / 2
        centered = (item['kind'] in {'heading', 'math'} and not obstacles and indent > .12
                    and abs(centre - (left + width / 2)) < width * .055 and box[2] - box[0] < .8 * width)
        entries.append({'index': index, 'indent': round(indent, 4), 'centered': centered})
    return entries


def merge_margin_notes(items, page_width):
    """Join a stack of short same-coloured lines at a page edge into one ``margin_note`` (WP4.7).

    Two or more consecutive one-to-three-word paragraphs in one pen colour that differs from
    the text around them, starting in the outer 30% of the page, are a side note written
    beside the main text (Lecture 26: green "Virtual / address").
    """
    def colour(item):
        if item.get('kind') != 'paragraph':
            return None
        segments = item.get('segments') or []
        if not segments or any('text' not in s for s in segments):
            return None
        colours = {((s.get('style') or {}).get('color') or (item.get('style') or {}).get('color') or '000000') for s in segments}
        return colours.pop() if len(colours) == 1 else None

    def short(item):
        text = ''.join(s.get('text', '') for s in item.get('segments') or []).strip()
        return 0 < len(text) <= 24 and len(text.split()) <= 3

    def edge(item):
        box = (item.get('layout') or {}).get('line_bbox') or (item.get('layout') or {}).get('bbox')
        return bool(box) and (box[0] < .3 * page_width or box[0] > .7 * page_width)

    def stacked(upper, lower):
        # A side note is one stack: the next line lies below and shares columns with the last.
        a, b = item_box(upper), item_box(lower)
        return min(a[2], b[2]) - max(a[0], b[0]) > 0 and b[1] >= a[1]

    output = []
    index = 0
    while index < len(items):
        item = items[index]
        pen = colour(item)
        end = index
        if pen and pen != '000000' and short(item) and edge(item):
            while (end + 1 < len(items) and colour(items[end + 1]) == pen and short(items[end + 1])
                   and stacked(items[end], items[end + 1])):
                end += 1
        before = colour(items[index - 1]) if index else None
        after = colour(items[end + 1]) if end + 1 < len(items) else None
        if end > index and before != pen and after != pen:
            run = items[index:end + 1]
            text = ' '.join(''.join(s['text'] for s in other['segments']).strip() for other in run)
            boxes = [(other.get('layout') or {}).get('bbox') for other in run if (other.get('layout') or {}).get('bbox')]
            layout = dict(run[0].get('layout') or {})
            first = layout.get('line_bbox')
            if first:
                layout['line_bbox'] = first
            if boxes:
                layout['bbox'] = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
            output.append({'kind': 'margin_note', 'segments': [{'text': text, 'style': {'color': pen}}], 'layout': layout})
            index = end + 1
            continue
        output.append(item)
        index += 1
    return output
