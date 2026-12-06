"""Local OCR verification. Keep disagreements; never compare scores across model families."""
from __future__ import annotations
import re
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\s.,;:!?'\"“”‘’•·—–_-]+", "", text)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = new
    return row[-1]


def disagreement(a, b):
    a, b = normalize(a), normalize(b)
    return edit_distance(a, b) / max(len(a), len(b), 1)


def matching_line(box, lines):
    def score(line):
        other = line["bbox"]
        ix = max(0, min(box[2], other[2]) - max(box[0], other[0]))
        iy = max(0, min(box[3], other[3]) - max(box[1], other[1]))
        a = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        b = max(1, (other[2] - other[0]) * (other[3] - other[1]))
        # A tiny fragment inside a whole line must not substitute for that line.
        return ix * iy / max(a, b)
    match = max(lines, key=score, default=None)
    return match if match and score(match) >= 0.5 else None


def operator_normalizer(context):
    """Use a connective actually present on this page, not a guessed mathematical conclusion."""
    declares_implies = bool(re.search(r"\bimplies\b", context, re.I))
    def correct(text):
        if not declares_implies or len(re.findall(r"[A-Z]", text)) < 2 or not re.search(r"\bimpl", text, re.I):
            return text
        # CTC often joins an operator/word to the following uppercase variable: "implkesS", "notD".
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
        def replacement(match):
            word = match.group()
            return "implies" if edit_distance(word.casefold(), "implies") <= 2 else word
        text = re.sub(r"\bimpl[a-z]{0,5}\b", replacement, text, flags=re.I)
        return re.sub(r"\b(?:and|not|or|xor|iff)\b", lambda m: m.group().lower(), text, flags=re.I)
    return correct


def declared_symbols(primary, color):
    context = " ".join(line["text"] for line in primary + color)
    if not re.search(r"\bpredicates?\b", context, re.I):
        return set()
    symbols = set()
    for line in primary + color:
        match = re.match(r"^\s*([A-Z])\s+the\b", line["text"])
        if match:
            symbols.add(match.group(1))
        if re.fullmatch(r"[A-Z]", line["text"].strip()):
            a = line["bbox"]
            for definition in primary + color:
                if not re.match(r"^the\b", definition["text"], re.I):
                    continue
                b = definition["bbox"]
                overlap = max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3]-a[1], b[3]-b[1]))
                if overlap > 0.65 and 0 <= b[0] - a[2] < 50:
                    symbols.add(line["text"].strip())
    return symbols if len(symbols) >= 3 else set()


def resolve_undeclared_symbol(text, alternative, symbols):
    """Only accept a suggested variable if every other part of the formula aligns exactly."""
    if not symbols or "implies" not in text.casefold():
        return text
    a, b = list(re.finditer(r"[A-Z]", text)), list(re.finditer(r"[A-Z]", alternative))
    if not a or len(a) != len(b):
        return text
    template_a = normalize(re.sub(r"[A-Z]", "§", text))
    template_b = normalize(re.sub(r"[A-Z]", "§", alternative))
    if template_a != template_b:
        return text
    if any(old.group() in symbols and old.group() != suggestion.group() for old, suggestion in zip(a, b)):
        return text
    result = list(text)
    for old, suggestion in zip(a, b):
        if old.group() not in symbols and suggestion.group() in symbols:
            result[old.start()] = suggestion.group()
    return "".join(result)


def fuse(primary, color, verified):
    if len(primary) != len(verified):
        raise ValueError("Verifier output count differs from input line count")
    output = []
    context = " ".join(line["text"] for line in primary + color)
    correct_operator = operator_normalizer(context)
    symbols = declared_symbols(primary, color)
    for line, secondary in zip(primary, verified):
        result = dict(line)
        alternate = matching_line(line["bbox"], color)
        a, b = line["text"], secondary["text"]
        c = alternate["text"] if alternate else ""
        variants = {"vision_enhanced": a, "paddle_rec": b, "vision_color": c}
        result["alternatives"] = variants
        a, b, c = correct_operator(a), correct_operator(b), correct_operator(c)
        result["text"] = a
        result["normalized_alternatives"] = {"vision_enhanced": a, "paddle_rec": b, "vision_color": c}
        result["text_postprocess"] = ["page_connective_lexicon"] if a != line["text"] else []
        result["verifier_confidence"] = secondary["confidence"]
        result["selected_by"] = "primary_retained"
        # A replacement needs two agreeing observations from distinct model families.
        if c and normalize(b) == normalize(c) and normalize(a) != normalize(c):
            result["text"] = c
            result["selected_by"] = "color_vision_and_paddle_agreement"
        before_symbols = result["text"]
        result["text"] = resolve_undeclared_symbol(result["text"], b, symbols)
        if result["text"] != before_symbols:
            result["text_postprocess"].append("declared_symbol_and_alternate_agreement")
            result["selected_by"] = "document_symbol_constraint"
        differences = [disagreement(result["text"], b)]
        if c:
            differences.append(disagreement(result["text"], c))
        result["ocr_disagreement"] = round(max(differences), 4)
        result["needs_review"] = max(differences) >= 0.18 or line["confidence"] < 0.8 or bool(result["text_postprocess"])
        if result["needs_review"]:
            result["review_reason"] = "OCR models disagree or primary score is low. Use the source crop."
        output.append(result)
    return output


class PaddleLineVerifier:
    def __init__(self, model_dir):
        from paddleocr import TextRecognition
        self.model = TextRecognition(model_name="PP-OCRv5_server_rec", model_dir=str(model_dir),
                                     device="cpu", enable_mkldnn=False, cpu_threads=4)

    def recognize(self, image, lines):
        import cv2
        if not lines:
            return []
        h, w = image.shape[:2]
        crops = []
        for line in lines:
            x1, y1, x2, y2 = [int(v) for v in line["bbox"]]
            x1, y1, x2, y2 = max(0, x1 - 2), max(0, y1 - 2), min(w, x2 + 3), min(h, y2 + 3)
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError("Empty line crop")
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            crops.append(crop)
        results = list(self.model.predict(crops, batch_size=8))
        return [{"text": r.json["res"]["rec_text"],
                 "confidence": float(r.json["res"]["rec_score"])} for r in results]
