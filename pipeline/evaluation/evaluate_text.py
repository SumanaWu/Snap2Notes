#!/usr/bin/env python3
"""Compare OCR on fixed manually transcribed development strips, without consulting labels in inference."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr.ocr_ensemble import normalize, edit_distance


def run(directory, labels):
    doc = json.loads((directory / "document.json").read_text(encoding='utf-8'))
    lookup = {p["id"]: p for p in doc["pages"]}
    rows = []
    for label in labels["pages"]:
        page = lookup[label["id"]]
        if page["source_sha256"] != label["source_sha256"]:
            raise ValueError("Source image mismatch")
        matrix = np.array(label["original_to_frame"]) @ np.linalg.inv(np.array(page["original_to_rectified"]))
        lines = []
        for line in page["ocr_lines"]:
            x1, y1, x2, y2 = line["bbox"]
            quad = cv2.perspectiveTransform(np.float32([[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]]), matrix)[0]
            lines.append({"text": line["text"], "center": quad.mean(axis=0).tolist(), "bbox": [*quad.min(axis=0), *quad.max(axis=0)]})
        for strip in label["text_strips"]:
            x1, y1, x2, y2 = strip["bbox"]
            selected = [l for l in lines if x1 <= l["center"][0] <= x2 and y1 <= l["center"][1] <= y2]
            # These annotations each cover a single physical line; join detached labels left-to-right.
            selected.sort(key=lambda l: l["bbox"][0])
            text = " ".join(l["text"] for l in selected)
            truth, hypothesis = normalize(strip["text"]), normalize(text)
            rows.append({"page": label["id"], "id": strip["id"], "reference": strip["text"],
                         "recognized": text, "edit_errors": edit_distance(truth, hypothesis),
                         "reference_characters": len(truth), "exact_normalized_match": truth == hypothesis})
    errors, characters = sum(r["edit_errors"] for r in rows), sum(r["reference_characters"] for r in rows)
    return {"strips": len(rows), "normalization": "NFKC, casefold, remove whitespace and selected punctuation; retain mathematical operators/parentheses.",
            "edit_errors": errors, "reference_characters": characters,
            "normalized_character_error_rate": round(errors / max(1, characters), 4),
            "exact_normalized_matches": sum(r["exact_normalized_match"] for r in rows), "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=Path(__file__).with_name("labels.json"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    labels = json.loads(args.labels.read_text(encoding='utf-8'))
    results = {"scope": "15 manually transcribed development strips, not held-out OCR accuracy.",
               "baseline": run(args.baseline, labels), "candidate": run(args.candidate, labels)}
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='rows'} for k,v in results.items() if isinstance(v,dict)},indent=2))
