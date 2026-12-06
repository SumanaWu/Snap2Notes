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
        return span(groups), [i for _, indices in sorted(groups, key=lambda g: (g[0][1], g[0][0]))
                              for i in indices]

    def columns(groups):
        splits = [split for split in whitespace_splits(groups, 0, page_width * .035)
                  if share_height(split[1], split[2])]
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
        if splits:
            _, top, bottom = max(splits, key=lambda split: split[0])
            return bands(top) + bands(bottom)
        return [side_by_side]

    return bands(list(regions.values())) if regions else []
