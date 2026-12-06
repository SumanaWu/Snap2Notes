#!/usr/bin/env python3
"""Evaluate manually inspected development regions. Labels are never used by inference."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognition.image_geometry import enhance_for_ocr


def evaluate(run_dir, labels):
    doc = json.loads((run_dir / "document.json").read_text(encoding="utf-8"))
    lookup = {p["id"]: p for p in doc["pages"]}
    region_rows, negative_rows = [], []
    for label in labels["pages"]:
        if label["id"] not in lookup:
            continue
        page = lookup[label["id"]]
        if label["source_sha256"] != page["source_sha256"]:
            raise ValueError("Evaluation image differs from annotated source")
        width, height = label["frame_size"]
        # Transform both image and predictions into the frozen annotation frame.
        transform = np.array(label["original_to_frame"]) @ np.linalg.inv(np.array(page["original_to_rectified"]))
        rgb = np.array(Image.open(run_dir / page["rectified_path"]).convert("RGB"))
        rgb = cv2.warpPerspective(rgb, transform, (width, height))
        ink = enhance_for_ocr(rgb) < 165
        masks = {kind: np.zeros((height, width), np.uint8) for kind in ["formula", "figure", "table"]}
        for b in page["blocks"]:
            if b["type"] not in masks:
                continue
            x1, y1, x2, y2 = b.get("crop_bbox", b["bbox"])
            polygon = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
            polygon = np.rint(cv2.perspectiveTransform(polygon, transform)[0]).astype(np.int32)
            cv2.fillPoly(masks[b["type"]], [polygon], 1)
        for region in label["regions"]:
            x1, y1, x2, y2 = region["bbox"]
            foreground = ink[y1:y2, x1:x2]
            covered = masks[region["type"]][y1:y2, x1:x2] > 0
            count = int(foreground.sum())
            if count == 0:
                raise ValueError("Annotated region has no foreground ink")
            coverage = float((foreground & covered).sum() / count)
            region_rows.append({"page": label["id"], "id": region["id"], "type": region["type"],
                                "ink_coverage": round(coverage, 4), "captured_at_90_percent": coverage >= 0.9})
        combined = np.maximum.reduce(list(masks.values()))
        for region in label["negative_regions"]:
            x1, y1, x2, y2 = region["bbox"]
            fraction = float(combined[y1:y2, x1:x2].mean())
            negative_rows.append({"page": label["id"], "id": region["id"],
                                  "visual_crop_area_fraction": round(fraction, 4),
                                  "false_capture_over_10_percent": fraction > 0.1})
    return {"run_version": doc["version"], "layout_model": doc["layout_model"],
            "scope": "Small manually inspected development/regression set; not held-out model accuracy.",
            "positive_regions": len(region_rows),
            "regions_captured_at_90_percent_ink": sum(r["captured_at_90_percent"] for r in region_rows),
            "mean_region_ink_coverage": round(float(np.mean([r["ink_coverage"] for r in region_rows])), 4),
            "negative_zones": len(negative_rows),
            "negative_zones_falsely_captured": sum(r["false_capture_over_10_percent"] for r in negative_rows),
            "regions": region_rows, "negatives": negative_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("labels.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    results = {"annotation_version": labels["annotation_version"],
               "definitions": {"ink_coverage": "Dark foreground pixels within each annotated required region covered by same-type output crops; merged groups are allowed.",
                               "false_capture": "More than 10% of a manually marked non-content zone included in formula/figure/table crops.",
                               "limitation": "Does not measure full-document OCR accuracy, unannotated misses, or generalization."},
               "baseline": evaluate(args.baseline.resolve(), labels),
               "candidate": evaluate(args.candidate.resolve(), labels)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: {k: v for k, v in value.items() if k not in ["regions", "negatives"]}
                      for key, value in results.items() if key in ["baseline", "candidate"]}, indent=2))


if __name__ == "__main__":
    main()
