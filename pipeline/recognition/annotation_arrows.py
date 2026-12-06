"""Recover isolated horizontal annotation arrows from source pixels, not prose."""
import re
import cv2
import numpy as np

ARROW = re.compile(r'(?:[←→↑↓↔⇐⇒⇑⇓⇔]|\\(?:leftarrow|rightarrow|uparrow|downarrow|leftrightarrow|Leftarrow|Rightarrow|to|gets))\s*$')


def horizontal_arrow(mask):
    """Classify a single connected, horizontal shaft with a two-sided head."""
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    mask = mask[y.min():y.max()+1, x.min():x.max()+1].astype(bool)
    h, w = mask.shape
    if h < 5 or w < 10 or not 1.35 <= w / h <= 9:
        return None
    # An arrow has a nearly continuous shaft along its middle, unlike < or >.
    row = int(mask.sum(axis=1).argmax())
    if mask[row].sum() < .65*w or not .24*h <= row <= .76*h:
        return None
    def left_head(a):
        head = a[:, :max(3, round(w*.48))]
        tail = a[:, max(1, round(w*.55)):]
        if not tail.size:
            return False
        thickness = max(1, round(h*.16))
        upper = np.flatnonzero(head[:max(1, row-thickness)].any(axis=0))
        lower = np.flatnonzero(head[min(h, row+thickness+1):].any(axis=0))
        if not len(upper) or not len(lower):
            return False
        # Both head arms must extend behind the tip. The other end is a shaft.
        if min(upper.max(), lower.max()) < max(2, round(w*.12)):
            return False
        if max(upper.min(), lower.min()) > .4*w:
            return False
        return (tail[:max(1, row-thickness)].sum() + tail[min(h,row+thickness+1):].sum()) <= max(2, tail.sum()*.10)
    left, right = left_head(mask), left_head(mask[:, ::-1])
    return '←' if left and not right else '→' if right and not left else None


def arrow_before(rgb, box, color):
    """Look only immediately left of the anchored word, in its pen hue."""
    x1, y1, x2, y2 = map(int, box)
    h = y2-y1
    if h < 8 or x1 <= 0:
        return None
    left, top = max(0, x1-round(2.6*h)), max(0, y1-round(.25*h))
    bottom = min(rgb.shape[0], y2+round(.25*h))
    crop = rgb[top:bottom, left:x1]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(int)
    target = cv2.cvtColor(np.array([[list(bytes.fromhex(color))]], np.uint8), cv2.COLOR_RGB2HSV)[0,0].astype(int)
    if target[1] < 75:
        return None
    d = abs(hsv[:,:,0]-target[0])
    mask = (np.minimum(d,180-d)<=10) & (hsv[:,:,1]>=70) & (hsv[:,:,2]>=50)
    kernel = max(1, min(5, 2*round(h*.045)+1))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kernel,kernel),np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for i, (x,y,w,ch,area) in enumerate(stats[1:], 1):
        gap = x1-(left+x+w)
        cy = top+y+ch/2
        if not (.18*h <= ch <= 1.35*h and .45*h <= w <= 2.5*h and
                0 <= gap <= .85*h and abs(cy-(y1+y2)/2)<=.45*h and area>=12):
            continue
        symbol = horizontal_arrow(labels[y:y+ch,x:x+w]==i)
        if symbol:
            candidates.append((symbol, (left+x,top+y,left+x+w,top+y+ch)))
    return candidates[0] if len(candidates)==1 else None


def recover_leading_arrows(items, rgb, ocr_lines, measure_color):
    """Only add an arrow with a unique text anchor and a matching pixel shape.

    Existing arrows and ink-run offsets are preserved; ambiguous cases abstain.
    """
    used = set()
    for item in items:
        if item.get('kind') not in ('paragraph','heading'):
            continue
        layout = item.get('layout', {})
        bounds = layout.get('line_bbox', layout.get('bbox'))
        if not bounds:
            continue
        segments = item.get('segments', [])
        for j, segment in enumerate(segments):
            literal = segment.get('text','')
            words = list(re.finditer(r'\b[^\W\d_][\w-]*\b', literal))
            if not words:
                continue
            # Prefer the segment start or the start of a colored annotation run.
            starts = {words[0].start()} if not literal[:words[0].start()].strip() else set()
            starts.update(r['start'] for r in segment.get('ink_runs', []) if r.get('color'))
            for word in words:
                pos = word.start()
                if pos not in starts:
                    continue
                before = literal[:pos].rstrip()
                previous = next((s for s in reversed(segments[:j]) if (s.get('text') or s.get('latex', '')).strip()), {})
                if ARROW.search(before or (previous.get('text') or previous.get('latex',''))):
                    continue
                anchors = set()
                for line in ocr_lines:
                    for token in (line, *line.get('words', [])):
                        if token['text'].strip().casefold() != word.group().casefold():
                            continue
                        b = tuple(map(int,token['bbox']))
                        if (min(b[2],bounds[2])-max(b[0],bounds[0])) >= .75*(b[2]-b[0]) and (min(b[3],bounds[3])-max(b[1],bounds[1])) >= .75*(b[3]-b[1]):
                            anchors.add(b)
                if len(anchors)!=1:
                    continue
                anchor = next(iter(anchors))
                color = measure_color(anchor)
                if not color or color == '000000':
                    continue
                candidate = arrow_before(rgb,anchor,color)
                if not candidate or candidate[1] in used:
                    continue
                # Do not split an existing style run in its middle.
                runs = segment.get('ink_runs',[])
                if any(r['start'] < pos < r['end'] for r in runs):
                    continue
                symbol, box = candidate
                segment['text'] = literal[:pos]+symbol+' '+literal[pos:]
                segment['ink_runs'] = sorted([dict(r, start=r['start']+(2 if r['start']>=pos else 0), end=r['end']+(2 if r['start']>=pos else 0)) for r in runs]+[{'start':pos,'end':pos+1,'color':color}],key=lambda r:r['start'])
                used.add(box)
                break
