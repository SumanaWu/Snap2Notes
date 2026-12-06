#!/usr/bin/env python3
"""PDF generation is separate so a lightweight Python environment can render cached results."""
import json
import os
from pathlib import Path
import sys
from xml.sax.saxutils import escape
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, KeepTogether, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from export.font_support import reportlab_font_candidates


def main(out):
    doc = json.loads((out / "document.json").read_text(encoding="utf-8"))
    # Embed glyphs. Unembedded CID fonts can extract correctly but paint blank in PDF viewers.
    candidates = reportlab_font_candidates()
    font = "NotesUnicode"
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            try:
                pdfmetrics.registerFont(TTFont(font, candidate))
                if not all(ord(ch) in pdfmetrics.getFont(font).face.charToGlyph for ch in "自动识别文字公式图示表格"):
                    continue
                break
            except Exception:
                continue
    else:
        raise RuntimeError("Set NOTES_PDF_FONT to an embeddable Unicode TrueType font, including CJK glyphs when needed.")
    body = ParagraphStyle("Body", fontName=font, fontSize=11, leading=16, spaceAfter=4,
                          wordWrap="CJK", textColor=colors.HexColor("#1c2a3a"))
    heading = ParagraphStyle("Heading", parent=body, fontSize=19, leading=25, spaceAfter=10)
    small = ParagraphStyle("Small", parent=body, fontSize=8, leading=12, textColor=colors.HexColor("#687688"))
    def visual_pair(a, b):
        if a["type"] not in ["figure", "table"] or b["type"] not in ["figure", "table"]:
            return False
        x, y = a["bbox"], b["bbox"]
        overlap = max(0, min(x[3], y[3]) - max(x[1], y[1])) / max(1, min(x[3]-x[1], y[3]-y[1]))
        return overlap > 0.5 and (x[2] <= y[0] or y[2] <= x[0])

    def paired_images(a, b):
        pair = sorted([a,b], key=lambda v:v["bbox"][0])
        pictures = [PILImage.open(out / block["crop_path"]) for block in pair]
        scale = min(481 / sum(pic.width for pic in pictures), 550 / max(pic.height for pic in pictures))
        columns = []
        widths = []
        for block, pic in zip(pair,pictures):
            label = "Figure" if block["type"] == "figure" else "Table"
            caption = Paragraph(f"{label} · {block['id']}" + (" · Review" if block.get("needs_review") else ""), small)
            image = Image(str(out/block["crop_path"]), width=pic.width*scale, height=pic.height*scale)
            image.hAlign="LEFT"
            columns.append([caption,image]);widths.append(pic.width*scale+6)
        row=Table([columns],colWidths=widths,hAlign="LEFT")
        row.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),0),
                                ("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),0)]))
        return KeepTogether([row,Spacer(1,9)])

    story = []
    for index, p in enumerate(doc["pages"]):
        if index:
            story.append(PageBreak())
        story.append(Paragraph(escape(p["source_name"]) + " | Organized notes", heading))
        story.append(Paragraph("Recognition draft. Check handwritten content against the source.", small))
        if p["boundary"]["needs_review"]:
            story.append(Paragraph("Check the detected page boundary against the full photo.", small))
        story.append(Spacer(1, 10))
        visible = [b for b in p["blocks"] if b["type"] != "ignore"]
        paired_ids = set()
        for i, b in enumerate(visible):
            if b["id"] in paired_ids:
                continue
            if i+1 < len(visible) and visual_pair(b,visible[i+1]):
                story.append(paired_images(b,visible[i+1]))
                paired_ids.add(visible[i+1]["id"])
                continue
            if b["type"] == "ignore":
                continue
            if b["type"] == "text" and b.get("text", "").strip():
                # Uncertain transcription stays in review/search data; visible notes use its source crop.
                if not b.get("needs_review"):
                    literal = b["text"]
                    parts, offset = [], 0
                    for run in b.get("ink_runs", []):
                        start, end = run["start"], run["end"]
                        parts.append(escape(literal[offset:start]))
                        parts.append('<font color="#%s">%s</font>' % (run['color'], escape(literal[start:end])))
                        offset = end
                    parts.append(escape(literal[offset:]))
                    text = ('<font color="#%s">%s</font>' %
                            (b.get("ink_color", "000000"), ''.join(parts).replace("\n", "<br/>")))
                    story.append(Paragraph(text, body))
                    continue
            path = out / b["crop_path"]
            iw, ih = PILImage.open(path).size
            base_scale = 493 / p["rectified_size"][0] * 1.15
            if b["type"] == "table":
                base_scale = max(base_scale, min(1.2, 320 / iw))
            scale = min(493 / iw, 570 / ih, max(base_scale, 18 / ih))
            label = {"formula": "Formula", "figure": "Figure", "table": "Table", "text": "Text crop"}[b["type"]]
            caption = Paragraph(f"{label} · {b['id']}" + (" · Review" if b.get("needs_review") else ""), small)
            pic = Image(str(path), width=iw * scale, height=ih * scale)
            pic.hAlign = "LEFT"
            story.append(KeepTogether([caption, pic, Spacer(1, 9)]))
        if not p["blocks"]:
            path = out / p["rectified_path"]
            iw, ih = PILImage.open(path).size
            scale = min(493 / iw, 620 / ih)
            story.append(Image(str(path), width=iw * scale, height=ih * scale))
    def footer(c, d):
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#687688"))
        c.drawString(40, 24, "Photo Notes | OCR draft - verify against source")
        c.drawRightString(A4[0] - 40, 24, str(d.page))
    pdf = SimpleDocTemplate(str(out / "organized_notes.pdf"), pagesize=A4,
                            leftMargin=40, rightMargin=40, topMargin=36, bottomMargin=42,
                            title="Organized photo notes", author="Local Notes Pipeline")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)

    c = canvas.Canvas(str(out / "searchable_originals.pdf"))
    c.setTitle("Photo notes - originals and corrected searchable pages")
    for p in doc["pages"]:
        # Keep both the entire photo and rectification. Cropping errors never erase content.
        for variant in ["original", "rectified"]:
            path = out / p[variant + "_path"]
            iw, ih = PILImage.open(path).size
            pw, ph = landscape(A4) if iw > ih else A4
            c.setPageSize((pw, ph))
            c.setFillColor(colors.HexColor("#1c2a3a"))
            c.setFont("Helvetica", 10)
            c.drawString(24, ph - 24, f"{p['source_name']} | {variant}")
            c.bookmarkPage(f"{p['id']}_{variant}")
            c.addOutlineEntry(f"{p['source_name']} - {variant}", f"{p['id']}_{variant}")
            scale = min((pw - 48) / iw, (ph - 70) / ih)
            dx, dy = (pw - iw * scale) / 2, 30 + ((ph - 70) - ih * scale) / 2
            c.drawImage(str(path), dx, dy, iw * scale, ih * scale)
            if variant == "rectified":
                lines = p["ocr_lines"]
            else:
                # Map rectified OCR line boxes back through the saved homography, without numpy.
                # Inverse supplied from quad_original for assets is not appropriate for line text.
                lines = []
            for line in lines:
                x1, y1, x2, y2 = line["bbox"]
                text = line["text"].strip()
                if not text:
                    continue
                size = max(3, (y2 - y1) * scale * 0.8)
                t = c.beginText(dx + x1 * scale, dy + (ih - y2) * scale)
                t.setTextRenderMode(3)
                t.setFont(font, size)
                natural = pdfmetrics.stringWidth(text, font, size)
                if natural > 0:
                    t.setHorizScale(max(1, (x2 - x1) * scale / natural * 100))
                t.textOut(text)
                c.drawText(t)
            c.setFont("Helvetica", 8)
            c.drawRightString(pw - 24, 14, f"{p['source_name']} | {variant} | OCR may contain errors")
            c.showPage()
    c.save()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
