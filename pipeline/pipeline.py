#!/usr/bin/env python3
"""Cross-platform local photo/handwriting -> native LaTeX and content-only PDF."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from recognition.image_geometry import area, clip_box, detect_document, enhance_for_ocr, intersection
from recognition.ink_color import annotate_ink

ROOT = Path(__file__).resolve().parent
VERSION = "0.5.0"
COLORS = {"text": "#2671b8", "formula": "#b86100", "figure": "#008a71", "table": "#8c4bb5"}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", str(path))]


def visual_blocks(raw, width, height, threshold, lines=None, model_name="PP-DocLayout_plus-L"):
    mapping = {"formula": "formula", "display_formula": "formula", "inline_formula": "formula",
               "image": "figure", "chart": "figure", "figure": "figure", "table": "table"}
    candidates = []
    for obj in raw:
        kind = mapping.get(obj["label"])
        contained = [l for l in (lines or []) if intersection(l["bbox"], obj["coordinate"]) /
                     max(1, area(l["bbox"])) > 0.6]
        math_lines = sum(math_candidate(l["text"]) for l in contained)
        if obj["label"] == "algorithm":
            kind = "formula" if math_lines else "figure"
        elif obj["label"] == "text" and math_lines >= 2 and math_lines / max(1, len(contained)) >= 0.4:
            kind = "formula"
        minimum = min(threshold, 0.25) if obj["label"] == "chart" else threshold
        if not kind or float(obj["score"]) < minimum:
            continue
        try:
            box = clip_box(obj["coordinate"], width, height)
        except ValueError:
            continue
        if area(box) > width * height * 0.88:
            continue
        candidates.append({"type": kind, "bbox": box, "text": "", "confidence": float(obj["score"]),
                           "source_label": obj["label"], "model_order": obj.get("order"),
                           "detector": model_name, "needs_review": float(obj["score"]) < 0.55})
    # Prefer a coherent region to fragments wholly inside it; preserve source labels/scores.
    candidates.sort(key=lambda b: area(b["bbox"]), reverse=True)
    kept = []
    for item in candidates:
        if any(intersection(item["bbox"], b["bbox"]) / max(area(item["bbox"]), 1) > 0.83 for b in kept):
            continue
        kept.append(item)
    return kept


def math_candidate(text):
    strong = len(re.findall(r"[=<>∑∫√±≤≥≠⇒∀∃∈∉⊂∪∩{}^⊃∧∨¬↔]", text))
    logic = bool(re.search(r"\b(?:implies|imples|iff|xor)\b", text, re.I))
    variables = len(re.findall(r"\b[A-Z]\b", text))
    return (strong >= 2 or (strong >= 1 and (len(text.split()) <= 12 or len(re.findall(r"\d", text)) >= 3))
            or (logic and variables >= 2 and len(text.split()) <= 25)
            or (len(re.findall(r"\d", text)) >= 3 and bool(re.search(r"[/％%]", text))
                and not re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", text)))


def expand_formula_context(blocks, lines, max_group_height=None):
    """Keep a mixed text/math line as one crop instead of detaching its inline symbols."""
    for block in blocks:
        if block["type"] != "formula":
            continue
        for line in lines:
            box, other = block["bbox"], line["bbox"]
            if intersection(box, other) / max(1, min(area(box), area(other))) > 0.45:
                block["bbox"] = [min(box[0], other[0]), min(box[1], other[1]),
                                 max(box[2], other[2]), max(box[3], other[3])]
    # Expansion may bring separate inline expressions into the same text line.
    merged = []
    for block in blocks:
        changed = True
        while changed:
            changed = False
            for other in list(merged):
                if block["type"] != "formula" or other["type"] != "formula":
                    continue
                a, b = block["bbox"], other["bbox"]
                overlap_x = max(0, min(a[2], b[2]) - max(a[0], b[0])) / max(1, min(a[2] - a[0], b[2] - b[0]))
                gap_y = max(a[1], b[1]) - min(a[3], b[3])
                nearby_rows = overlap_x > 0.55 and gap_y < min(a[3] - a[1], b[3] - b[1]) * 0.35
                if max_group_height and max(a[3], b[3]) - min(a[1], b[1]) > max_group_height:
                    nearby_rows = False
                if intersection(a, b) / max(1, min(area(a), area(b))) > 0.2 or nearby_rows:
                    block["bbox"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    block["confidence"] = min(block["confidence"], other["confidence"])
                    block["needs_review"] |= other["needs_review"]
                    merged.remove(other)
                    changed = True
                    break
        merged.append(block)
    return merged


def join_inline_fragments(lines):
    """Attach detached short labels (H, b., etc.) only to a nearby line on the same baseline."""
    output = [dict(line) for line in lines]
    for fragment in list(output):
        if fragment not in output or len(fragment["text"].strip()) > 3:
            continue
        a = fragment["bbox"]
        matches = []
        for other in output:
            if other is fragment or len(other["text"].strip()) <= 3:
                continue
            b = other["bbox"]
            overlap = max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))
            gap = max(a[0], b[0]) - min(a[2], b[2])
            if overlap > 0.65 and 0 <= gap < min(50, max(a[3] - a[1], b[3] - b[1]) * 1.5):
                matches.append((gap, other))
        if not matches:
            continue
        other = min(matches, key=lambda item: item[0])[1]
        parts = sorted([fragment, other], key=lambda line: line["bbox"][0])
        variant_names = set(fragment.get("alternatives", {})) | set(other.get("alternatives", {}))
        other["alternatives"] = {name: " ".join(part.get("alternatives", {}).get(name) or part["text"] for part in parts)
                                 for name in variant_names}
        other["text"] = " ".join(part["text"] for part in parts)
        other["bbox"] = [min(a[0], other["bbox"][0]), min(a[1], other["bbox"][1]),
                         max(a[2], other["bbox"][2]), max(a[3], other["bbox"][3])]
        other["confidence"] = min(fragment["confidence"], other["confidence"])
        other["needs_review"] = bool(fragment.get("needs_review")) or bool(other.get("needs_review"))
        other["selected_by"] = "inline_fragments_joined"
        output.remove(fragment)
    return output


def operator_disagreement(alternatives):
    signatures = set()
    for text in alternatives.values():
        if text:
            text = text.replace("—", "-").replace("–", "-")
            signatures.add("".join(re.findall(r"[=<>¬∃∀∈∉≤≥+*/^\-]", text)))
    return len(signatures) > 1


def assemble_blocks(layout, lines, width, height, threshold, rgb=None, model_name="PP-DocLayout_plus-L"):
    lines = join_inline_fragments(lines)
    blocks = expand_formula_context(visual_blocks(layout, width, height, threshold, lines, model_name), lines, height * 0.48)
    if rgb is not None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        for block in blocks:
            x1, y1, x2, y2 = clip_box(block["bbox"], width, height)
            border = y2 >= height * 0.97 or x1 <= width * 0.02 or x2 >= width * 0.98
            dark = float(gray[y1:y2, x1:x2].mean()) < float(np.median(gray)) * 0.60
            dark_fraction = float((gray[y1:y2, x1:x2] < np.median(gray) * 0.45).mean())
            tiny_dark_border = (y2 >= height * 0.97 and y2 - y1 < height * 0.08
                                and dark_fraction > 0.18 and block["confidence"] < 0.65)
            hints = " ".join(line["text"].lower() for line in lines
                             if intersection(line["bbox"], block["bbox"]) / max(1, area(line["bbox"])) > 0.5)
            browser_ui = (y1 < height * 0.03 and y2 - y1 < height * 0.18 and x2 - x1 > width * 0.8
                          and "bookmarks" in hints and "history" in hints)
            if block["type"] == "figure" and browser_ui:
                block.update(type="ignore", needs_review=True,
                             exclusion_reason="Browser toolbar identified from menu OCR and border-strip geometry.")
            if (block["type"] == "figure" and border and (dark or tiny_dark_border) and np.median(gray) > 140
                    and area(block["bbox"]) < width * height * 0.16):
                block.update(type="ignore", needs_review=True,
                             exclusion_reason="Possible dark foreground object at photo boundary; verify in review page.")
    menu_text = " ".join(l["text"].casefold() for l in lines if l["bbox"][1] < height * 0.06)
    if "bookmarks" in menu_text and "history" in menu_text:
        top_lines = [l for l in lines if l["bbox"][1] < height * 0.15]
        toolbar = [0, 0, width, min(height, int(max(l["bbox"][3] for l in top_lines)) + 4)]
        covered = any(b["type"] == "ignore" and intersection(toolbar, b["bbox"]) / max(1, area(toolbar)) > 0.8 for b in blocks)
        if not covered:
            blocks.append({"type": "ignore", "bbox": toolbar, "text": "", "confidence": None,
                           "detector": "Browser UI rule", "needs_review": True,
                           "exclusion_reason": "Browser menu OCR at top edge, independent of visual-model proposals."})
    for line in lines:
        try:
            box = clip_box(line["bbox"], width, height)
        except ValueError:
            continue
        if any(intersection(box, b["bbox"]) / max(area(box), 1) > 0.38 for b in blocks):
            continue
        is_math = math_candidate(line["text"])
        blocks.append({"type": "formula" if is_math else "text", "bbox": box,
                       "text": line["text"], "confidence": float(line["confidence"]),
                       "alternatives": line.get("alternatives", {}),
                       "ocr_disagreement": line.get("ocr_disagreement"),
                       "selected_by": line.get("selected_by", "single_engine"),
                       "text_postprocess": line.get("text_postprocess", []),
                       "detector": "OCR math heuristic" if is_math else "OCR",
                       "needs_review": is_math or bool(line.get("needs_review")) or float(line["confidence"]) < 0.8
                           or operator_disagreement(line.get("alternatives", {}))})
    blocks = expand_formula_context(blocks, lines, height * 0.48)
    formulas = [b for b in blocks if b["type"] == "formula"]
    blocks = [b for b in blocks if b["type"] != "text" or
              not any(intersection(b["bbox"], f["bbox"]) / max(1, area(b["bbox"])) > 0.6 for f in formulas)]
    # XY-cut separates columns when a real whitespace gutter exists; otherwise row bands.
    blocks = reading_order(blocks, width)
    for i, block in enumerate(blocks, 1):
        block["id"] = f"b{i:03d}"
        block["reading_order"] = i
    return blocks


def reading_order(blocks, width):
    if len(blocks) < 2:
        return blocks
    intervals = sorted((b["bbox"][0], b["bbox"][2]) for b in blocks)
    merged = []
    for x1, x2 in intervals:
        if merged and x1 <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], x2)
        else:
            merged.append([x1, x2])
    if len(merged) > 1:
        gaps = [(merged[i + 1][0] - merged[i][1], (merged[i + 1][0] + merged[i][1]) / 2)
                for i in range(len(merged) - 1)]
        gap, cut = max(gaps)
        if gap > max(24, width * 0.035):
            left = [b for b in blocks if b["bbox"][2] <= cut]
            right = [b for b in blocks if b["bbox"][0] >= cut]
            if left and right:
                return reading_order(left, width) + reading_order(right, width)
    # A full-width heading can hide a column gutter. First separate header/body by a real y-gap.
    spans = sorted((b["bbox"][1], b["bbox"][3]) for b in blocks)
    merged_y = []
    for y1, y2 in spans:
        if merged_y and y1 <= merged_y[-1][1]:
            merged_y[-1][1] = max(merged_y[-1][1], y2)
        else:
            merged_y.append([y1, y2])
    if len(merged_y) > 1:
        gap, cut = max((merged_y[i + 1][0] - merged_y[i][1], (merged_y[i + 1][0] + merged_y[i][1]) / 2)
                       for i in range(len(merged_y) - 1))
        if gap >= 8:
            top = [b for b in blocks if b["bbox"][3] <= cut]
            bottom = [b for b in blocks if b["bbox"][1] >= cut]
            if top and bottom:
                return reading_order(top, width) + reading_order(bottom, width)
    return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))


def save_assets(page, out, diagnostic=False):
    image = Image.open(out / page["rectified_path"]).convert("RGB")
    rgb = np.asarray(image) if diagnostic else None
    w, h = image.size
    inverse = np.linalg.inv(np.array(page["original_to_rectified"]))
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    active = set()
    for b in page["blocks"]:
        b["bbox"] = clip_box(b["bbox"], w, h)
        if diagnostic and b["type"] == "text" and b.get("text") and not b.get("needs_review"):
            b.pop("ink_color", None)
            b.pop("ink_runs", None)
            item = {"kind": "paragraph", "layout": {}, "segments": [b]}
            annotate_ink([item], rgb, b["bbox"], page["ocr_lines"])
        x1, y1, x2, y2 = b["bbox"]
        pad = max(8, int(min(w, h) * 0.01))
        crop = [max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)]
        b["crop_bbox"] = crop
        corners = np.float32([[crop[0], crop[1]], [crop[2], crop[1]],
                              [crop[2], crop[3]], [crop[0], crop[3]]])
        b["quad_original"] = cv2.perspectiveTransform(corners[None], inverse)[0].round(3).tolist()
        b["crop_path"] = f"assets/{page['id']}/{b['id']}.png"
        active.add(b["id"] + ".png")
        dest = out / b["crop_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        image.crop(crop).save(dest)
        if x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
            b["needs_review"] = True
            b["edge_warning"] = "Region touches image boundary; source content may be truncated."
        color = COLORS.get(b["type"], "#888888")
        draw.rectangle(b["bbox"], outline=color, width=max(2, w // 550))
        draw.text((x1 + 2, max(0, y1 - 13)), f"{b['id']} {b['type']}", fill=color)
    page["overlay_path"] = f"pages/{page['id']}_overlay.jpg"
    overlay.save(out / page["overlay_path"], quality=93)
    asset_dir = out / "assets" / page["id"]
    if asset_dir.exists():
        for stale in asset_dir.glob("*.png"):
            if stale.name not in active and re.fullmatch(r"(?:b\d{3,}|manual_\d+)\.png", stale.name):
                stale.unlink()


def apply_corrections(document, corrections):
    pages = {p["id"]: p for p in document["pages"]}
    seen = set()
    for edited in corrections["pages"]:
        if edited["id"] in seen or edited["id"] not in pages:
            raise ValueError("Unknown or duplicate correction page id")
        seen.add(edited["id"])
        p = pages[edited["id"]]
        block_ids = set()
        new = []
        for i, b in enumerate(edited["blocks"], 1):
            if b["type"] not in {*COLORS, "ignore"}:
                raise ValueError("Unknown block type")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", b["id"]) or b["id"] in block_ids:
                raise ValueError("Invalid or duplicate block id")
            block_ids.add(b["id"])
            new.append({**b, "bbox": clip_box(b["bbox"], *p["rectified_size"]),
                        "reading_order": i, "human_edited": True})
        p["blocks"] = new


def build_review(document, out):
    data = json.dumps(document, ensure_ascii=False).replace("</", "<\\/")
    template = (ROOT / "review_template.html").read_text(encoding="utf-8")
    (out / "review.html").write_text(template.replace("__DOCUMENT_JSON__", data), encoding="utf-8")


def find_pdf_python(requested):
    candidates = [requested or sys.executable]
    if not requested:
        candidates.extend(str(p) for p in (Path.home() / ".cache/codex-runtimes").glob("*/dependencies/python/bin/python3"))
    for candidate in candidates:
        result = subprocess.run([candidate, "-c", "import reportlab, PIL"], capture_output=True)
        if result.returncode == 0:
            return candidate
    raise RuntimeError("PDF dependencies missing. Install reportlab and Pillow, or use --pdf-python /path/to/python")


def main():
    from runtime.runtime_support import configure_environment,resolve_vlm
    from ocr.ocr_backends import create_ocr,select_ocr_engine
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Image file or directory (recursive)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/latest")
    parser.add_argument("--pdf-mode", choices=["content", "diagnostic"], default="content",
                        help="Content-only native LaTeX output (default), or legacy diagnostic export")
    parser.add_argument("--formula-work", type=Path, default=ROOT / ".cache/formulas")
    parser.add_argument("--vlm-python", help="Isolated Python interpreter with the selected VLM backend")
    parser.add_argument("--vlm-backend", choices=["auto","mlx","transformers"],default="auto")
    parser.add_argument("--vlm-device",choices=["auto","cpu","cuda","mps"],default="auto")
    parser.add_argument("--vlm-quantization",choices=["none","4bit"],default="none")
    parser.add_argument("--vlm-model", type=Path)
    parser.add_argument("--vlm-verifier", type=Path)
    parser.add_argument("--no-vlm-verifier",action="store_true",help="Use only the primary document VLM")
    parser.add_argument("--text-font",help="fontspec font name or installed font file")
    parser.add_argument("--cjk-font",help="fontspec CJK font name or installed font file")
    parser.add_argument("--tex-engine",help="XeLaTeX executable name or full path; auto-discovered when omitted")
    parser.add_argument("--paddle-device",default="cpu",help="Paddle device, e.g. cpu or gpu:0")
    parser.add_argument("--layout-model", default="PP-DocLayoutV3", choices=["PP-DocLayoutV3", "PP-DocLayout_plus-L"])
    parser.add_argument("--model-dir", type=Path, help="Defaults to models/<layout-model>_infer")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--ocr", choices=["auto", "paddle", "tesseract", "vision", "ensemble"], default="auto")
    parser.add_argument("--ocr-det-dir",type=Path,default=ROOT/"models/PP-OCRv5_server_det_infer")
    parser.add_argument("--ocr-rec-dir", type=Path, default=ROOT / "models/PP-OCRv5_server_rec_infer")
    parser.add_argument("--vision-bin", type=Path, default=ROOT / "bin/vision_ocr")
    parser.add_argument("--pdf-python", help="Python interpreter with reportlab; automatically discovered when omitted")
    parser.add_argument("--render-only", action="store_true", help="Reuse document.json; skip inference")
    parser.add_argument("--rebuild-blocks", action="store_true", help="With --render-only, rebuild grouping from cached raw layout/OCR")
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true", help="Reuse matching cached per-image inference")
    parser.add_argument("--ocr-passes", type=int, choices=[1, 2], default=2,
                        help="Paddle OCR on the enhanced view only (1) or also on the colour view (2)")
    parser.add_argument("--crop-line-height", type=int, default=0,
                        help="Size VLM crops so a text line is this many pixels tall (0: enlarge to 1400 px as before)")
    parser.add_argument("--verify-policy", choices=["all", "regions", "selective", "none"], default="regions",
                        help="Which VLM crops the verifier re-reads: regions and focus crops (all), every region "
                             "(regions), regions the draft may have wrong (selective), or none")
    parser.add_argument("--verify-scale", type=float, default=0,
                        help="Verifier crops are not enlarged beyond this factor (0: same crop as the draft model)")
    parser.add_argument("--fast", action="store_true",
                        help="Speed preset: --ocr-passes 1 --verify-scale 1 (about 27%% faster; see PLAN.md M6)")
    parser.add_argument("--second-verifier", type=Path,
                        help="Optional second verifier (e.g. models/Qwen3-VL-8B-Instruct-4bit); differing lines are voted with the draft")
    parser.add_argument("--column-mode", choices=["stacked", "side-by-side"], default="stacked",
                        help="Whole-page columns (e.g. a two-panel whiteboard): one after another, or next to each other")
    args = parser.parse_args()
    if args.fast:
        args.ocr_passes, args.verify_scale = 1, args.verify_scale or 1
    # The OCR and content stages run in two processes on macOS; keep one wall-clock origin.
    started = float(os.environ.setdefault("SNAP2NOTES_T0", repr(time.time())))
    args.model_dir = args.model_dir or ROOT / "models" / (args.layout_model + "_infer")
    args.ocr=select_ocr_engine(args.ocr,args.ocr_det_dir,args.vision_bin)
    for name,value in [("NOTES_TEXT_FONT",args.text_font),("NOTES_CJK_FONT",args.cjk_font),("NOTES_TEX_ENGINE",args.tex_engine)]:
        if value:os.environ[name]=value
    if args.pdf_mode=='content':
        from export.tex_support import check_tex_environment
        try:os.environ['NOTES_TEX_ENGINE']=check_tex_environment(args.tex_engine)
        except RuntimeError as error:parser.error(str(error))
    if args.pdf_mode == "content":
        try:
            vlm_options = resolve_vlm(ROOT, args.vlm_backend, args.vlm_python, args.vlm_model,
                                      args.vlm_verifier, args.vlm_device, args.vlm_quantization)
        except RuntimeError as error:
            parser.error(str(error))
        if args.no_vlm_verifier:
            vlm_options['verifier'] = None
        fine_model = ROOT / "models/PP-DocLayout_plus-L_infer/inference.pdiparams"
        if not fine_model.is_file() and not args.render_only:
            parser.error("Fine layout model missing. Run python download_model.py --model baseline")
    pdf_python = find_pdf_python(args.pdf_python) if args.pdf_mode == "diagnostic" else None
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ["pages", "assets", "originals", "raw"]:
        (out / name).mkdir(exist_ok=True)
    if args.render_only:
        document = json.loads((out / "document.json").read_text(encoding='utf-8'))
        if args.rebuild_blocks:
            for page in document["pages"]:
                raw = json.loads((out / "raw" / f"{page['id']}_layout.json").read_text(encoding='utf-8'))
                rgb = np.array(Image.open(out / page["rectified_path"]).convert("RGB"))
                page["blocks"] = assemble_blocks(raw, page["ocr_lines"], *page["rectified_size"], args.threshold, rgb,
                                                  document.get("layout_model", args.layout_model))
            document["version"] = VERSION
    else:
        if not args.input or not args.input.exists():
            parser.error("--input must be an existing image or directory")
        files = [args.input] if args.input.is_file() else list(args.input.rglob("*"))
        files = sorted([f for f in files if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
                        and not f.resolve().is_relative_to(out)], key=natural_key)
        if args.limit:
            files = files[:args.limit]
        if not files:
            parser.error("No supported images found")
        if not args.model_dir.is_dir():
            parser.error("Model missing. Run download_model.py first or supply --model-dir")
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(ROOT / ".cache/paddlex"))
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
        load_start = time.time()
        from paddleocr import LayoutDetection
        from ocr.ocr_backends import cpu_threads
        model = LayoutDetection(model_name=args.layout_model, model_dir=str(args.model_dir),
                                device=args.paddle_device, enable_mkldnn=False, cpu_threads=cpu_threads())
        ocr_backend=create_ocr('vision' if args.ocr=='ensemble' else args.ocr,
            args.ocr_det_dir,args.ocr_rec_dir,args.vision_bin,args.paddle_device)
        verifier = None
        if args.ocr == "ensemble":
            from ocr.ocr_ensemble import PaddleLineVerifier, fuse
            verifier = PaddleLineVerifier(args.ocr_rec_dir)
        ocr_timings = {"model_load": round(time.time() - load_start, 2), "pages": []}
        model_digest = hashlib.sha256((args.model_dir / "inference.pdiparams").read_bytes()).hexdigest()
        verifier_digest = hashlib.sha256((args.ocr_rec_dir / "inference.pdiparams").read_bytes()).hexdigest() if verifier or args.ocr=='paddle' else ""
        detector_digest=hashlib.sha256((args.ocr_det_dir/'inference.pdiparams').read_bytes()).hexdigest() if args.ocr=='paddle' else ''
        document = {"version": VERSION, "coordinate_system": "rectified image pixels; top-left origin; xyxy",
                    "ocr_engine": args.ocr, "layout_model": args.layout_model, "layout_weights_sha256": model_digest,
                    "verifier_weights_sha256": verifier_digest, "pages": [],
                    "limitations": ["No ground-truth accuracy measurement provided.",
                                    "Automatic transcription may contain symbol or handwriting errors.",
                                    "Content mode renders native LaTeX; compilation does not prove transcription correctness.",
                                    "Bright-page/screen boundary detection may fail on dark boards.",
                                    "All input photos retained; no automatic deduplication."]}
        failures = []
        for index, file in enumerate(files, 1):
            start = time.time()
            pid = f"p{index:03d}"
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            signature = f"{VERSION}|{digest}|{args.ocr}|{args.threshold}|{model_digest}|{verifier_digest}|{detector_digest}"
            if args.ocr_passes == 1:
                signature += "|single-pass"
            cache_path = out / "raw" / f"{pid}_page.json"
            if args.resume and cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding='utf-8'))
                if cached.get("cache_signature") == signature:
                    raw_cached = json.loads((out / "raw" / f"{pid}_layout.json").read_text(encoding='utf-8'))
                    rgb_cached = np.array(Image.open(out / cached["rectified_path"]).convert("RGB"))
                    cached["blocks"] = assemble_blocks(raw_cached, cached["ocr_lines"], *cached["rectified_size"],
                                                       args.threshold, rgb_cached, args.layout_model)
                    cached["source_name"] = file.name
                    write_json(cache_path, cached)
                    document["pages"].append(cached)
                    print(f"[{index}/{len(files)}] {file.name}: reused", flush=True)
                    continue
            try:
                image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
                rgb = np.array(image)
                original_file_path = f"originals/{pid}_source{file.suffix.lower()}"
                shutil.copy2(file, out / original_file_path)
                original = f"originals/{pid}.jpg"
                image.save(out / original, quality=97)
                rectified, matrix, boundary = detect_document(rgb)
                path = f"pages/{pid}.png"
                Image.fromarray(rectified).save(out / path)
                ocr_path = out / "pages" / f"{pid}_ocr.png"
                enhanced = enhance_for_ocr(rectified)
                Image.fromarray(enhanced).save(ocr_path)
                ocr_start = time.time()
                lines = ocr_backend.recognize(ocr_path)
                streams = {"vision_enhanced" if verifier else args.ocr: lines}
                if args.ocr=='paddle' and args.ocr_passes==2:
                    from ocr.ocr_backends import merge_paddle_views
                    color_lines=ocr_backend.recognize(out/path)
                    streams={'paddle_enhanced':lines,'paddle_color':color_lines}
                    lines=merge_paddle_views(lines,color_lines)
                if verifier:
                    color_lines = ocr_backend.recognize(out / path)
                    paddle_lines = verifier.recognize(enhanced, lines)
                    streams = {"vision_enhanced": lines, "vision_color": color_lines, "paddle_rec": paddle_lines}
                    lines = fuse(lines, color_lines, paddle_lines)
                ocr_seconds = time.time() - ocr_start
                layout_start = time.time()
                # Below .30, low-score enclosing proposals can suppress valid inner layout regions.
                result = list(model.predict(str(out / path), threshold=min(args.threshold, 0.30), layout_nms=True))[0]
                raw = result.json["res"]["boxes"]
                ocr_timings["pages"].append({"id": pid, "ocr": round(ocr_seconds, 2),
                                             "layout": round(time.time() - layout_start, 2),
                                             "total": round(time.time() - start, 2)})
                height, width = rectified.shape[:2]
                blocks = assemble_blocks(raw, lines, width, height, args.threshold, rectified, args.layout_model)
                warnings = []
                if boundary["needs_review"]:
                    warnings.append(boundary["reason"])
                if len(lines) < 3:
                    warnings.append("Sparse OCR; text may be missing.")
                warnings.append("OCR confidence is not a calibrated correctness probability.")
                page = {"id": pid, "source_name": file.name, "source_sha256": digest,
                        "cache_signature": signature, "original_path": original,
                        "original_file_path": original_file_path,
                        "original_size": list(image.size), "rectified_path": path,
                        "rectified_size": [width, height], "original_to_rectified": matrix.tolist(),
                        "boundary": boundary, "ocr_lines": lines, "blocks": blocks, "warnings": warnings,
                        "ocr_streams": streams,
                        "quality": {"laplacian_variance": float(cv2.Laplacian(enhanced, cv2.CV_64F).var())},
                        "processing_seconds": round(time.time() - start, 2)}
                write_json(out / "raw" / f"{pid}_layout.json", raw)
                write_json(out / "raw" / f"{pid}_ocr.json", lines)
                write_json(cache_path, page)
                document["pages"].append(page)
                print(f"[{index}/{len(files)}] {file.name}: {len(lines)} OCR lines, {len(blocks)} blocks ({page['processing_seconds']}s)", flush=True)
            except Exception as exc:
                failures.append({"source": file.name, "error": str(exc)})
                print(f"FAILED {file.name}: {exc}", file=sys.stderr, flush=True)
        document["failures"] = failures
        ocr_timings["total"] = round(time.time() - started, 2)
        document["timings"] = {"ocr_stage": ocr_timings}
        if not document["pages"]:
            write_json(out / "failures.json", failures)
            raise RuntimeError("All images failed; see failures.json")
        if sys.platform == "darwin" and args.pdf_mode == "content":
            # Replace the OCR process so Paddle's native destructors do not run
            # alongside the next inference stage.
            write_json(out / "document.json", document)
            print("OCR saved; starting content export in a fresh process.", flush=True)
            os.execv(sys.executable, [*sys.orig_argv, "--render-only"])
    if args.corrections:
        apply_corrections(document, json.loads(args.corrections.read_text(encoding="utf-8")))
    for page in document["pages"]:
        save_assets(page, out, diagnostic=args.pdf_mode == "diagnostic")
    document["summary"] = {"images_processed": len(document["pages"]),
        "blocks": {kind: sum(b["type"] == kind for p in document["pages"] for b in p["blocks"]) for kind in COLORS},
        "blocks_flagged_for_review": sum(bool(b.get("needs_review")) for p in document["pages"] for b in p["blocks"])}
    document["summary"]["ignored_regions"] = sum(b["type"] == "ignore" for p in document["pages"] for b in p["blocks"])
    write_json(out / "document.json", document)
    if args.pdf_mode == "diagnostic":
        build_review(document, out)
        subprocess.run([pdf_python, "-m", "export.pdf_export", str(out)], cwd=ROOT, check=True)
    else:
        from recognition.vlm_content import build as build_vlm
        # Release large Paddle inference objects before the isolated Metal worker.
        if not args.render_only:
            del model, verifier,ocr_backend
            import gc
            gc.collect()
        content_timings = {}
        build_vlm(out,out,args.formula_work/'vlm',vlm_options['model'],vlm_options['python'],vlm_options['verifier'],
            backend=vlm_options['backend'],device=vlm_options['device'],quantization=vlm_options['quantization'],paddle_device=args.paddle_device,
            use_verifier=not args.no_vlm_verifier, timings=content_timings, column_mode=args.column_mode, line_height=args.crop_line_height, verify_policy=args.verify_policy, verify_scale=args.verify_scale, second_verifier=args.second_verifier)
        document["content_engine"] = "local_document_vlm"
        document['vlm_runtime']={k:str(v) if isinstance(v,Path) else v for k,v in vlm_options.items()}
        document["summary"]["human_action_required"] = False
        document.setdefault("timings", {})["content_stage"] = content_timings
        document["timings"]["wall_total"] = round(time.time() - started, 2)
        write_json(out / "document.json", document)
    summary = {k:v for k,v in document["summary"].items() if args.pdf_mode == "diagnostic" or k != "blocks_flagged_for_review"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Output:", out)
    if document.get("failures"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
