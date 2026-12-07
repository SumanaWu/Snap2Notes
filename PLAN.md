# Snap2Notes iteration plan

This file is divided by iteration into three parallel parts: **Iteration 3** (the third round, sections 3.x), **Iteration 4** (the fourth round, sections 4.x) and **Iteration 5** (the fifth round, sections 5.x).

---

# Iteration 3 Third-round iteration plan

> Status: the third round (Iteration 3) is complete and merged into main; the delivery notes for each milestone are in section 3.8. For the fourth round see the Iteration 4 part below.
> Basis: the final report (two iterations), the repository's latest commit `c56d89a`, the most recent local web run (3 images: Lecture 26 handwritten notes, Circulation/flux handwritten notes, the Slice Rank whiteboard), and three comparison screenshots.

---

## 3.0 One-sentence goal

While keeping everything "fully local and fully automatic", raise the output from "text and formulas roughly correct" to "**faithfully reproducing the notes**": colours, highlights, boxes, underlines, arrows and bold are all kept; figures become real vector graphics (neat boxes, smooth curves); typesetting and alignment are sensible; Word export is added; and the whole is faster and more accurate.

---

## 3.1 Diagnosis of the current state (root causes found in the code and in this run's results)

I compared the latest run's `content.json` against the code item by item; nearly every problem can be traced to a specific cause:

### 3.1.1 Lost colours
| Symptom | Root cause |
|---|---|
| All red content on the whiteboard image (the title, Q, Def, Diagonal Lemma, the red writing in the right column) turns black | `ink_color.InkRegion` estimates the paper colour **per recognition region** (85th percentile) and requires ≥82% of the ink in the region to fall into one hue window; in a whiteboard column red and black are written together, with uneven lighting, glare, and a low-saturation red marker, so `color()` returns `None`. In addition, per-word colouring relies on string matching "VLM text ↔ OCR words"; on the whiteboard the OCR words and the VLM text differ a lot, so they do not match |
| The green "Virtual address" in Lecture 26 turns black | Same as above, plus this passage is split into three separate paragraphs "Virtual"/"address"/"VA", and single words are too short (<6 characters) for fuzzy matching |
| The cyan highlight on the title "# Lecture 26" is lost | `InkRegion.highlight()` **recognises only yellow** (H 20–39); cyan/pink/green highlighters are all missed |
| The handwritten blue/red writing in the Circulation image is in fact kept | This shows blue and red work on paper when a passage is a single colour; the problems are concentrated in "mixed-colour regions" and "whiteboards" |

### 3.1.2 Lost bold, boxes, underlines and arrows
- `markdown_items()` contains the line `re.sub(r'\*\*([^*]+)\*\*', r'\1', line)`, which **actively deletes the bold that the VLM outputs**.
- The IR has no "boxed", "underline" or "strikethrough" fields, so the red-boxed formulas `∫_C F·n ds` and `∮ M dy − N ds`, the `x+y+z=0_n` box on the whiteboard, and the `no distinct` underline have nowhere to go.
- There is only one kind of arrow, in `annotation_arrows.py`: a **horizontal arrow of the same colour immediately to the left of the text**. The slanted arrow of "this means ↙ pointing to a formula", the vertical "↓" arrow and the long curved arrow "VA → 2^10/2^6" are all outside what it recognises.

### 3.1.3 Figures are screenshots
- `recognition_regions()` saves `figure` regions directly with `crop.save()` as PNG and inserts them. There is no vectorisation step at all.
- Lecture 26's `[VF# | Page]`, `[7 | 6]` and `[8 | 9]` are in fact "bit-field boxes"; Circulation is 3-D coordinate axes + a closed curve + coloured vectors.

### 3.1.4 Layout problems (the second large part of the whiteboard image shifted right)
Two overlapping bugs have been located:
1. `join_source_rows()` merges lines of two **different regions** when their baselines are close. The last line of the left column, "then sr(T)=|A|.", and the first line of the right column are merged into one paragraph whose bbox spans both columns (`[52,227,1194,886]`).
2. This full-width bbox prevents `layout_bands()` from finding the gap between columns, so the two columns are treated as one; `column_tex()` then computes indentation from the **left edge of the whole page**, the right column's content gets an indent of about 0.45, and the whole thing shifts right.

In addition:
- In Lecture 26 the two lines "How wide…⇒4" and "How many…⇒2^7" are merged into one paragraph; "How many entries in the page table?" is wrongly centred; `2^8` is recognised as `2`.
- The margin annotation (the green "Virtual address") is treated as body text and broken up.
- The hand-drawn horizontal lines separating the sections on the whiteboard are not reproduced.

### 3.1.5 Accuracy
Typical misreadings on the whiteboard image: `O(2.7551^n)` → `O(27751^n)`, `x^α y^β z^γ` → `x^n y^n z^n`, `|α|` → `|a|`, plus Lecture 26's `2^8` → `2`. What they have in common: **decimal points, Greek letters, superscripts**, all places where both the GLM draft and the Qwen re-read are error-prone, and where there is currently no "disagreement detection" to trigger a re-read.

### 3.1.6 Speed (about 3.5 minutes for 3 images)
From `pipeline.log`:
- **The OCR stage ≈ 69 s** (26 s + 21 s + 22 s), because PP-OCRv5 *server* detection + recognition runs **twice** per image (the enhanced image + the colour image, `merge_paddle_views`), plus PP-DocLayoutV3.
- After that `os.execv` starts a new process and reloads: PP-DocLayout_plus-L (the second layout model) → GLM-OCR → Qwen3-VL, so **every job cold-loads 4 sets of models**.
- GLM inference totals about 25 s and the Qwen re-read about 60 s; Qwen re-reads **every** region and **every** focus crop (up to 12 per page), regardless of whether GLM is already reliable. The two large whiteboard regions, one per column (7.5 s / 14 s), are the slowest single items.
- Finally the XeLaTeX compile.
- All stages are serial, and no per-stage timings are written into the results.

---

## 3.2 New core design: Note IR v3 (a unified intermediate representation)

The basis of all changes is to upgrade `content.json` into an IR that can express "styles + annotations + vector graphics", and then **generate the PDF/LaTeX, Word and Markdown exporters all from the same IR**, guaranteeing that the three formats agree.

```jsonc
{
  "schema": "note-ir-3",
  "pages": [{
    "source_size": [w, h],
    "palette": {"ink": ["000000", "C0392B", "2E6FD0", "2E8B57"], "paper": "FBF8EF"},
    "sections": [                       // new: sections by layout (the whiteboard's two large parts, separated by rules)
      {"id": "s1", "column": 0, "items": [...]}
    ],
    "items": [
      {"kind": "paragraph", "segments": [
        {"text": "Def (Slice Rank)", "style": {"color": "C0392B", "bold": false, "underline": true}},
        {"latex": "T: X^3 \\to \\mathbb{F}_3", "style": {"color": "000000"}}
      ], "layout": {...}},
      {"kind": "math", "latex": "...", "style": {"box": {"color": "C0392B"}}},
      {"kind": "annotation_arrow", "from": "item:12", "to": "item:9", "color": "2E6FD0", "shape": "curve"},
      {"kind": "diagram", "diagram_type": "bitfield|axes_plot|shapes", "scene": {...}, "fallback_png": "figures/p001_002.png"},
      {"kind": "rule"}                  // a separator line on the whiteboard
    ]
  }]
}
```

- `style` uniformly contains: `color`, `highlight` (any colour), `bold`, `underline`, `strike`, `box` (border colour).
- Reading compatibility with the old fields (`ink_color`, `ink_runs`, `highlight`) is kept, so old caches can be re-rendered directly with `--render-only`.
- `diagram.scene` is an export-format-independent vector scene (nodes, rectangles, line segments, splines, arrows, text labels), which each exporter translates into TikZ / SVG / a Word table respectively.

---

## 3.3 Work breakdown

### WP1 Word (.docx) export ✅ Done
**Approach: generate directly from the IR with python-docx; formulas are batch-converted by pandoc into editable OMML.**

Not "pandoc converting .tex/.md straight to docx", because that loses colours, highlights, boxes, indentation and two-column layout.

1. Create `pipeline/export/docx_content.py`:
   - paragraphs/headings → Word paragraphs, headings use the Heading styles;
   - `style.color` → `w:color`; `highlight` → `w:shd` (shading, supports any colour, not limited to Word's 16 highlight colours); `bold/underline/strike` → the corresponding run properties;
   - `box` → paragraph border (`w:pBdr`, same colour as the original box), an inline box uses a single-cell table;
   - indentation → paragraph left indent; two columns → per the WP5 strategy, by default "sections stacked vertically", optionally Word columns;
   - `rule` → a bottom-border line on the paragraph;
   - figures: bit-field boxes → **real Word tables** (editable); coordinate plots → a high-resolution PNG rendered from the same scene (with the SVG bundled as well).
2. Formulas: write all LaTeX formulas of a page into one temporary Markdown file, convert it to docx with **one** pandoc call, take each `m:oMath`/`m:oMathPara` in order from the generated `document.xml` and insert them back into the python-docx document; also add colour to the OMML `m:r` so coloured formulas are coloured in Word too. When pandoc is unavailable, fall back to `latex2mathml` + MathML→OMML.
3. Arrows: in Word, first fall back to inline arrow symbols (`→ ↓ ↙`) in the same colour; **no** floating drawing objects (see open question 2 in section 3.6).
4. Integration: generate `notes.docx` at the end of `compile_content()`; add `docx` to `export/{kind}` in `web/app.py`; add a "Word" button in `web/static`; add `python-docx` to `bootstrap.py`/`requirements.txt`, and have `doctor.py` check for pandoc.
5. Tests: `tests/test_docx_content.py` checks that the number of OMML objects equals the number of formulas, that colour/shading/border properties are present, and the number of tables and images; open once each in Word and LibreOffice for a manual check.

**Acceptance**: all three sample images export to .docx; every formula is editable in Word; colours, highlights and boxes match the PDF.

### WP2 Speed ✅ Done (90 s target not reached)
Target: **the same 3 images, cold start ≤ 90 s, ≤ 45 s with models resident** (measure first, then decide; see 3.2).

1. **Per-stage timing**: write `timings` (loading, OCR, layout, GLM, Qwen, focus, compile) into `document.json` and show them in the web app. Get a baseline first, then optimise item by item, recording before/after for each optimisation (needed for the report).
2. **Run OCR only once**: change the two passes (colour image + enhanced image) to one (or re-recognise only low-confidence lines on the second view); evaluate replacing the server version with PP-OCRv5 *mobile* det/rec: OCR is now only used for location and assistance and no longer decides the final text, so the mobile version is accurate enough. The OCR stage is expected to drop from about 69 s to 15–25 s.
3. **Keep only one layout model**: change the two passes of PP-DocLayoutV3 + PP-DocLayout_plus-L to run only V3 by default, with plus-L run additionally only when V3 finds no figure/formula.
4. **Resident model service**: the web app starts a long-lived worker process (MLX GLM + Qwen + Paddle) and jobs are sent to it through a queue, avoiding reloading 4 sets of models for every job; the CLI keeps the existing one-shot mode.
5. **Selective re-reading (largest gain)**: Qwen no longer unconditionally re-reads all regions. It re-reads only when: the GLM output triggers `math_risk`, contains Greek letters/decimals/superscripts, disagrees strongly with the OCR text, the region is a whiteboard/mixed-colour writing, or the GLM output cannot be parsed. Focus crops are likewise generated only where there is disagreement. Qwen calls are expected to drop by 50–70%.
6. **Splitting large regions**: the one-big-region-per-column on the whiteboard (14 s) is cut by line bands into several medium blocks queued in parallel, which reduces the length of each generation and can also improve accuracy.
7. **Set `max_tokens` by crop size**, to avoid small crops using the 3072 limit;
8. **Pipeline overlap**: page N's VLM inference runs in parallel with page N+1's OCR (Paddle on the CPU, MLX on the GPU, not competing for resources).
9. XeLaTeX: compile once, only when needed; generating Word/Markdown does not depend on the compile finishing.

### WP3 Accuracy ✅ Partly done
1. **Evaluation set first**: write reference answers for these 3 images + the two existing examples (text, formulas, the colour of every word, styles, figure types, layout sections) and put them in `pipeline/evaluation/iter3/`. Metrics: CER/WER, exact-match rate of normalised formulas, colour accuracy, style recall (boxes/highlights/underlines/arrows), number of layout errors, time per page. In addition, prepare 3–5 new photos **not used for tuning** as an independent test set (section 5.3 of the report needs this).
2. **GLM↔Qwen disagreement detection**: align the two results by token; when the disagreement concentrates on digits/decimal points/Greek letters/super- and subscripts, automatically generate a high-magnification focus crop and read it once more, with a three-way vote (GLM, Qwen, focus). This directly targets errors like `2.7551`, `α/β/γ`, `2^8`.
3. **Prompt improvements**: require "one line of source text corresponds to one line of output", keep `**bold**`, state explicitly "Greek letters and decimals may appear", forbid completion.
4. **Whiteboard preprocessing**: flatten the lighting (divide by a background estimated with large-kernel morphology) and remove glare before sending to the VLM; for whiteboard photos where perspective correction currently does not succeed, first do whiteboard quadrilateral detection (existing logic) + on failure crop by the content's bounding box.
5. Evaluate Qwen3-VL-8B 4bit as the re-reading model (confirmed): first compare it with 4B only on the evaluation set for CER, formula match rate, colour/style accuracy and time, without changing the default model during the comparison; accuracy decides (taking somewhat longer is acceptable), and if 8B is better, switch to 8B.

### WP4 Faithful transcription: colours, highlights, boxes, underlines, bold, arrows ✅ Done
Overall idea: **pixel detection handles "whether there is one, where, and what colour", the VLM handles "what the content is"**; the two are aligned and then written into the IR. Do not rely purely on the VLM describing styles (the 4B model tends to make things up).

1. **Whole-page ink colour map (replacing per-region estimation)** `recognition/ink_palette.py`
   - First flatten the whole page's background (whiteboards especially need this), then cluster the ink pixels in Lab colour space to get this page's palette (black, red, blue, green, …); every pixel gets a colour label.
   - Each OCR word/line gets its colour by a pixel majority vote; VLM text is mapped back to OCR lines by "line band + character position ratio", no longer requiring approximate string matching.
   - Output colours "snap" to the palette's centre colours, avoiding a dozen slightly different colour codes for the same pen.
2. **Highlights of any colour**: detect patches that are "large, of low ink density, under the text, and different from the paper colour" (morphological opening removes the strokes), supporting cyan/yellow/pink/green. The cyan highlight of the title "Lecture 26" will be recognised.
3. **Boxes**: find closed contours on the colour-separated ink map, approximate them as quadrilaterals with `approxPolyDP`, and if the inside contains text/formulas → `style.box = {color}`. Output: LaTeX `\fcolorbox`/`tcolorbox`, a Word paragraph border, Markdown with an HTML `<span style="border">`.
4. **Underlines**: a horizontal stroke below a word's baseline with a length close to the word's → `underline`. (The whiteboard's "no distinct", "cap set", and the lines under each section.)
5. **Bold**: keep the VLM's `**…**`; at the same time compare the stroke width (distance transform) with the page median, mark clearly thicker lines as bold, and adopt it only when the two agree.
6. **Arrows (generalised)**: rewrite `recognition/annotation_arrows.py`:
   - the stroke components left after removing recognised text/formulas/boxes → skeletonise → find the two endpoints, and detect a "V"-shaped arrowhead at an endpoint;
   - the arrow's tail/head snap to the nearest content item (paragraph, formula, box) respectively, producing `annotation_arrow{from,to,color,shape}`;
   - rendering: the PDF uses TikZ `tikzmark`/`remember picture` to draw a curved arrow of the same colour between the two pieces of content ("this means ↙ formula", "VA ⟶ 2^10/2^6"); simple adjacent arrows are still inlined as `→ ↓`; Word/Markdown fall back to inline symbols.
7. **Margin annotations**: small writing in a different colour in the blank space to the left or right of the body text (the green "Virtual address") is merged into one annotation block, rendered as a side note in the same colour (LaTeX `\marginpar` or small text beside the corresponding line).

### WP5 Figure vectorisation (no more screenshots) ✅ Done (bitfield and axes_plot only)
New module `recognition/diagrams/`: classify first, then process; **every type keeps the original-image screenshot as a fallback for low confidence**.

1. **Figure classification**: decide between `bitfield` (boxes/bit fields), `axes_plot` (coordinate plots), `shapes` (general geometric figures) and `sketch` (cannot be parsed, fall back to the screenshot) from geometric features such as the proportion of straight lines, the number of rectangles, long axis lines + arrowheads.
2. **Regularising boxes/quadrilaterals (bitfield/shapes)**
   - contour → quadrilateral approximation → angles snapped to 0°/90°, box heights unified within a row, edges aligned to a grid, detection of internal vertical dividers;
   - the text inside the cells is read by OCR/VLM (`VF#`, `Page`, `7`, `6`, `VA=17`, `14`);
   - the `⇓` arrows and labels between boxes become scene elements;
   - output: LaTeX uses TikZ nodes (or a bordered `tabular`, which is more stable), Word uses a real table, Markdown an HTML table. Irregular hand-drawn quadrilaterals become neat rectangles.
3. **Smooth redrawing of coordinate plots (axes_plot)**
   - Hough/LSD find long straight lines as the axes, and the endpoint arrows determine the direction; OCR reads the axis labels (x, y, z) and places them at the corresponding endpoints;
   - the coloured vectors (red k, blue T, black n) are separated by the colour map and become straight arrows, with labels carrying the vector symbol;
   - the remaining curved strokes: skeleton → ordered point list → smooth spline fit (periodic spline/Fourier descriptors for closed curves, removing hand tremor), outputting 12–20 control points; the small direction arrows on the curve are kept as `decorations.markings`;
   - output: TikZ `\draw plot[smooth cycle]`; the same scene is rendered by matplotlib to SVG + a 300 dpi PNG for Word/Markdown.
4. **Scene exporters**: `export/scene_tikz.py`, `export/scene_svg.py`, one scene reused in three places.
5. **Self-check**: rasterise the vector result and compute the Chamfer distance/IoU against the original ink; below a threshold, automatically fall back to the screenshot and record it in the diagnostics.

### WP6 Smarter typesetting ✅ Done
1. **Fix the bugs**: `join_source_rows()` forbids merging across columns/regions (the two items must belong to the same column and have a reasonable x gap); `column_tex()` computes indentation relative to the left edge **of the column it is in**, not of the whole page.
2. **Section model**: first recognise the "large parts" (the whiteboard's two large left and right blocks, hand-drawn separator lines, title underlines), then arrange the lines within each section. By default a two-column whiteboard is output **stacked vertically**, with the second large part left-aligned with the first (exactly the effect you asked for); the `--column-mode side-by-side` option is kept.
3. **Keep source line breaks**: VLM output is matched line by line to OCR line bands and merged only within the same source line, so "How wide…⇒4" and "How many…⇒2^7" are restored to two lines.
4. **Tighten the centring rule**: only headings or clearly stand-alone centred formulas are centred, preventing "How many entries in the page table?" from being centred.
5. **Question–answer alignment**: a question and the answer on its right (e.g. "How wide is the page table? 5") stay on the same line, and formulas in the answer are aligned on `⇒`/`=`.
6. **Separator lines**: the hand-drawn horizontal lines on the whiteboard → `rule` items, drawn as thin horizontal lines in the PDF/Word.

---

## 3.4 Files involved
| Module | Change |
|---|---|
| `recognition/vlm_content.py` | Selective re-reading, disagreement detection, prompts, keeping bold, splitting large regions, IR v3 assembly |
| `recognition/ink_color.py` → `ink_palette.py` | Whole-page palette, highlights of any colour, colour snapping |
| `recognition/annotation_arrows.py` | General arrow detection and anchoring |
| `recognition/marks.py` (new) | Detection of boxes, underlines, bold, separator lines |
| `recognition/diagrams/` (new) | Figure classification, box regularisation, coordinate-plot redrawing, self-check |
| `reconstruction/document_layout.py` | Cross-column merge fix, section model, in-column indentation, keeping line breaks |
| `export/latex_content.py` | Style rendering (boxes/underlines/highlights of any colour), TikZ figures, arrow overlays, sections |
| `export/docx_content.py` (new) | Word export |
| `export/markdown_content.py` | Styles (HTML span), SVG figures |
| `export/scene_tikz.py`, `scene_svg.py` (new) | Vector scene export |
| `pipeline.py`, `ocr/ocr_backends.py` | Single-pass OCR, mobile model option, timing, pipeline overlap |
| `web/jobs.py`, `web/app.py`, `web/static/*` | Resident worker, Word export button, timing display |
| `tests/`, `evaluation/iter3/` | New unit tests + evaluation set and scripts |

---

## 3.5 Implementation order and milestones
Ordered as "lay the foundation first, then get visible results, finally polish"; each step can be reviewed on its own:

| Stage | Content | Output/acceptance | Status |
|---|---|---|---|
| M0 Baseline | Per-stage timing + evaluation-set reference answers + evaluation script | Baseline table of the current version's accuracy/colour/layout/time | ✅ Done |
| M1 Layout fixes | WP6.1–6.4 (two bugs + line breaks + centring) | The whiteboard's second part is left-aligned with the first; the two Lecture 26 lines are no longer merged | ✅ Done |
| M2 IR v3 + Word | IR upgrade, old-cache compatibility, WP1 Word export | All three images export to an editable .docx | ✅ Done |
| M3 Colours and styles | WP4.1–4.5 (palette, highlights, boxes, underlines, bold) | The whiteboard's red writing, the green annotation, the cyan highlight and the red-boxed formulas are reproduced correctly | ✅ Done |
| M4 Arrows | WP4.6–4.7 | Arrows such as "this means ↙", "↓", "VA ⟶" are kept | ✅ Done |
| M5 Vector figures | WP5 | Lecture 26's boxes become neat tables/TikZ; the Circulation coordinate plot is smoothly redrawn | ✅ Done (bitfield + axes_plot; for the other types see section 3.8) |
| M6 Speed | WP2 | Reach or approach ≤90 s cold start / ≤45 s resident | ✅ Done (90 s not reached, see section 3.8) |
| M7 Accuracy | WP3.2–3.5 | Errors of the 2.7551, α/β/γ, 2^8 kind are fixed; results on the independent test set | ✅ Done (partly, see section 3.8) |
| M8 Wrap-up | Full tests, README, development_history/06, material for section 5.3 of the report | Before/after comparison table, a commit for each change | ✅ Done |

This round is the complete Iteration 3 in the report (deadline 10 December). Execution priority: **M0 → M1 → M2 → M3 → M6 → M7 (including the 8B evaluation) → M4 → M5 → M8**. If time runs short, M4/M5 first do the two types "box regularisation" and "coordinate plots", and the rest goes into the report's Future Work.

---

## 3.6 Open questions for you to confirm

**Confirmed (12/6)**:
1. Two-column whiteboards are by default **stacked top to bottom, left-aligned** (the `--column-mode side-by-side` option is kept).
2. In Word, arrows fall back to **inline symbols**, and coordinate plots are inserted as **high-resolution images** (with the SVG bundled as well).
3. **Evaluate the larger Qwen3-VL-8B (4bit)**: by default first compare its effect and time with 4B **using only the evaluation data**, and **do not make it the default model for now** during the comparison. The judgement **rests mainly on accuracy** (CER/WER, formula match, colour/style, etc.); **time is not the most important thing**, and taking somewhat longer is fine; if 8B works better, switch to the better 8B as the re-reading model.
4. The speed-up target is set for this **Apple Silicon Mac** (confirmed: OK).
5. This round **goes into the 10 December report**; this is the complete Iteration 3. So the evaluation set, baseline and before/after comparison are done first (M0), and every stage records its commit and before/after data.

The original questions (all answered above, kept for the record):

1. **Default output for two-column whiteboards**: stacked vertically and left-aligned (my recommendation, matching the effect you described), or kept side by side?
2. **Arrows and coordinate plots in Word**: arrows fall back to inline symbols and coordinate plots are inserted as high-resolution images (recommended, stable); or build native, editable Word drawing objects (a lot of work, poor compatibility)?
3. **Whether a larger model is allowed**: if the evaluation shows that Qwen3-VL-8B (4bit, about 5–6 GB) clearly improves accuracy in the disagreement regions, can it be optional/the default? This increases the first download and the time per run.
4. **Speed measurement environment**: is the "about 3.5 minutes CPU" you mentioned a web run on this Apple Silicon Mac (the log shows the VLM going through MLX/GPU and Paddle through the CPU)? Is it OK to set the target times for this machine?
5. **Report scope**: should this round go into the 10 December report as Iteration 3? If so, I will do the evaluation and the before/after comparison first, to make sure there is reportable data.

---

## 3.7 Risks
- Automatic parsing of arrows and figures will misjudge complex sketches → each type gets a confidence threshold and a screenshot fallback; better to leave something out than to get it wrong.
- Colour clustering may judge dark blue as black under colour casts/low light → palette snapping + keep black at low confidence.
- A resident worker increases memory use (GLM + Qwen 4bit about 6 GB) → released automatically after an idle timeout.
- Selective re-reading may miss places where GLM is confident but wrong → tune the trigger conditions on the evaluation set, and keep an `--always-verify` option.

---

## 3.8 Progress record (delivery notes for each milestone)

All numbers come from actual runs (this M1 Pro 16 GB Mac; cold start = new process + empty transcription cache); the evaluation script is `pipeline/evaluation/iter3/evaluate_iter3.py`, and the full results are saved in `pipeline/evaluation/iter3/results/`.

### M0 Baseline ✅
- **Changes**: `document.json` gains `timings` (OCR stage: model loading, per-page OCR/layout; content stage: fine layout, GLM, Qwen (regions/focus separately), assembly, compile; `wall_total`). New `pipeline/evaluation/iter3/`: hand-written reference answers for 10 images (`make_references.py` → `references/*.json`, with line-by-line text and formulas, the ink colour of each line/passage, highlights/boxes/underlines/separator lines, arrows, figure types, layout checks) and an evaluation script (CER/WER, exact match of normalised formulas, colour accuracy and coloured recall/precision, style recall, arrow recall, vectorised figures, the number of layout errors based on the PDF text coordinates, time per page).
- **Evaluation set**: dev = the 3 images of this run + 2 examples; held-out = the 5 `test*` uploaded images (2 blackboards, 3 coloured note pages), **not looked at for tuning in this round**. Note: these 5 were run once in the web app during the second round, so they are not fully independent; `data/` contains no never-processed photos, so **for section 5.3 of the report it would be best if you provided another 3–5 brand-new photos** as a truly independent test set.
- **Baseline (current code, `c56d89a` + timing)**:

| Set | CER | WER | Formula exact match | Colour accuracy | Coloured-word recall | Style recall | Arrows | Vector figures | Layout errors | s/page |
|---|---|---|---|---|---|---|---|---|---|---|
| dev (5 images) | 0.111 | 0.099 | 66/98 (0.67) | 0.974 | 0.41 | 0/8 | 0/4 | 0/4 | 8/9 | 73.0 |
| held-out (5 images) | 0.059 | 0.118 | 66/75 (0.88) | 0.985 | 0.95 | 2/3 | 5/6 | – | 0/0 | 62.9 |

- Time breakdown (dev, 5 images, 365 s in total): OCR stage 112 s (two OCR passes per page, about 18–22 s), fine layout 7 s, GLM 69 s (65 requests), Qwen 172 s (65 requests, of which focus 49 s), compile 1.6 s.
- The problems exposed by the baseline match the diagnosis: the whiteboard's red/blue writing coloured 0/20, the right column shifted right as a whole, the two Lecture 26 questions merged and centred, `2^8`→`2`, `O(2.7551^n)`→`O(27751^n)`, `\log(3)` cut to `g(3)` on the complexity page.
- Commit: `ac1750e`. In addition, the same 3 images named in the PLAN were run separately from a cold start on the `M0` worktree: **216.8 s** (OCR stage 71.6 s, GLM 41.2 s, Qwen 95.6 s), as the speed baseline for M6.
- Note: during M1 the anchor of one layout check was changed from "Trivially" to "Q (Cap" (in the source image Trivially itself is indented, so the original check was unreasonable); `results/m0_baseline.json` was recomputed with the new reference answers, and the baseline is still 8/9.

### M1 Layout fixes ✅
- **Changes** (`reconstruction/document_layout.py`, `recognition/marks.py` (new), `export/latex_content.py`, `export/markdown_content.py`, `recognition/vlm_content.py`, `pipeline.py`):
  1. `join_source_rows()`: merge only "real single lines" (with an OCR line box, or a region one line high); whole-column regions (role=column) are never merged → the whiteboard's "then sr(T)=|A|." is no longer stuck to the first line of the right column.
  2. New `split_source_rows()`: sequence-align the OCR lines (grouped by line centre, short fragments merged into the nearest line) with the VLM text and split paragraphs at source line breaks (split only before a space or a formula, and the next line must "come back to the left"); each piece gets its own `line_bbox` → "How wide…⇒4 / How many…⇒2^7" and "…virtual machine. / OS breaks…" are restored as separate lines.
  3. A new shared layout plan `plan_page()` (LaTeX/Markdown, later Word too): whole-page columns (the whiteboard's two large blocks) are by default **stacked top to bottom, each with indentation computed relative to its own column's left edge**, and `--column-mode side-by-side` keeps them side by side; indentation subtracts the figures/annotations to the left on the same line ("obstacles"), and centring is given only to headings/formulas with no obstacle on the left.
  4. Order within a column: regions stay contiguous; only a single-item region (a figure, a one-line formula) that falls between two lines of another region and overlaps it horizontally is inserted there → Lecture 26's [8|9] box is placed after "17 bit VA…".
  5. `marks.detect_rules()`: hand-drawn separator lines on the whiteboard (thin, long ≥45% of the column width, starting from the left margin, with text above and below, not crossing the core of the text, not a notebook's printed rule running across the whole page, not a wide highlighter band) → `rule` items; the PDF draws a thin line, Markdown outputs `***`.
- **Results** (same transcription cache, re-laid out only; `results/m1_layout.json`):

| Set | CER | Layout errors | Style recall | Coloured-word recall |
|---|---|---|---|---|
| dev baseline → M1 | 0.111 → 0.111 | **8/9 → 0/9** | 0/8 → 2/8 (2 separator lines) | 0.41 → 0.41 |
| held-out baseline → M1 | 0.059 → 0.059 | 0/0 → 0/0 | 2/3 → 2/3 | 0.95 → 0.94 |

- **Deviations/notes**: midway through M1 the held-out CER once rose to 0.10; I looked at the output differences of h1/h5 to locate the cause (general logic errors: single-item insertion treated an annotation on the right as "in-flow" content, and small one-line-high regions were no longer merged); what was fixed were general rules, not tuning for these two images; in the end held-out equals the baseline. Question–answer same-line alignment (WP6.5) was not implemented separately; the existing line-by-line output already keeps "How wide is the page table? 5" on one line.
- Commit: see the hash in the next record, M2 (the M1 commit).

### M2 IR v3 + Word export ✅
- M1's commit hash: `48c1b6c`.
- **Changes**:
  1. `export/note_ir.py` (new): IR v3 (`schema: note-ir-3`). Paragraph segments are unified as `{text|latex, style}`, with `style` = `color / highlight (any colour) / bold / underline / strike / box{color}`; segments are concatenated as is (checked: all 241 existing segment boundaries carry their own spaces). `upgrade()` converts the old cache's `ink_color / ink_runs / highlight / ink_row_colors` into v3 (splitting segments by ink span), so `--render-only`, `--compile-only` and old web jobs can all use it directly. `compile_content()` upgrades at the start and writes `content.json` back as v3.
  2. LaTeX: output `\textbf`, `\uline`/`\sout` (adding `ulem`), `\color`, a `\colorbox` of any colour (multi-word highlights are split into one box per word, so long sentences can wrap), and `\fcolorbox` boxes according to `style`; boxes around a whole passage/whole formula; per-row colours of aligned formulas read from `row_colors`.
  3. Markdown: bold uses `**`, colour/highlight/underline/strikethrough/box use `<span style>`, coloured formulas are wrapped in `<div style>` (the design in PLAN section 3.4; the 3 original "Markdown has no colour" unit tests were updated accordingly).
  4. `export/docx_content.py` (new): python-docx generates `notes.docx` directly from the IR, sharing `plan_page()` with the PDF (indentation, centring, whole-page columns stacked top to bottom by default, side by side in a borderless table for `side-by-side`). All formulas are converted to OMML with **one** pandoc call (one paragraph `F{n}Z $…$` per formula, then the `m:oMath` taken back by number) and inserted as editable Word equations; formula runs get `w:color` / `w:shd`, aligned formulas (`m:eqArr`) are coloured per row; inline boxes `m:borderBox`, boxes around a whole formula/whole passage use a single-cell table with a coloured border; text colour `w:color`, highlights of any colour `w:shd`, boxes `w:bdr`, bold/underline/strikethrough; separator line = paragraph bottom border; tables = Word tables; figures = embedded images. Formulas that pandoc cannot parse fall back to italic LaTeX source and are counted. Bit-field boxes as real tables, coordinate plots as high-resolution images and arrows as inline symbols are wired in during M5/M4 respectively (the IR's `diagram` already inserts its image from `fallback_png`).
  5. Integration: `compile_content()` generates `notes.docx` after the PDF, with statistics written into `automatic_diagnostics.json` (a Word error does not affect the PDF); `requirements.txt` adds `python-docx` and `pypandoc_binary`; `doctor.py` checks the `docx` module and pandoc; a web `export/docx` route (for old jobs without `notes.docx`, generated on the spot with the pipeline environment) + a "Download Word" button.
  6. Tests: `tests/test_docx_content.py` (IR upgrade, each LaTeX style with an actual XeLaTeX compile, Markdown styles, number of OMML in Word = number of formulas, colour/shading/border/strikethrough/underline/separator-line properties, numbers of tables/images, pandoc failure fallback, stacked/side-by-side columns, export of a real run); `web/tests` adds two cases: Word download and on-the-spot generation for an old job. All 110 pipeline and 9 web unit tests pass.
- **Results** (the M1 transcription cache re-rendered with `--render-only` into `data/iter3_runs/m2/`; `results/m2_ir3_word.json`):

| Set | CER | Formula match | Colour accuracy | Coloured-word recall | Layout errors | Word: formulas→OMML |
|---|---|---|---|---|---|---|
| dev (5 images) | 0.111 (M1 0.111) | 66/98 | 0.974 | 0.41 | 0/9 | **100/100**, 0 fallbacks, 4 figures |
| held-out (6 images) | 0.059 (M1 0.059) | 66/75 | 0.983 | 0.94 | 0/0 | **89/89**, 0 fallbacks |

  Word generation (including one pandoc call): about 0.45 s for the 5 dev pages. The IR/export changes do not change the recognition results, and the metrics equal M1's (the evaluation script supports both v3's `row_colors` and the `**`/HTML tags in Markdown).
- **Deviations/notes**: this machine has no LibreOffice, and I did not drive Word automatically (I did not want to open the user's Word while unattended). I read the docx back with pandoc to check content and order, and checked the layout with macOS Quick Look (Quick Look does not render formulas); **Sumana needs to open `data/iter3_runs/m2/dev/notes.docx` in Word once to check the formula display manually**. Markdown now carries HTML styles; renderers such as GitHub show the colours, while plain-text viewers will see the tags.

### M3 Colours and styles ✅
- **Changes**:
  1. `recognition/ink_palette.py` (new) `PagePalette`: find the ink after flattening the whole page's background, **taking the page's most common pen (the mode) as "black"** (a black pen on a whiteboard leans blue-grey, on yellow paper it leans warm), and cluster by hue relative to "black" in Lab's a/b plane to get the page's palette; fit only inside OCR text boxes (excluding whiteboard frames, magnets, the view out of the window); remove printed rules/margin lines running across; colour output snaps to the palette's centre colours (one colour code per pen for the whole page). Word colour = the projection of the median a/b of the ink in that box along the "black→pen" direction (≥0.42 and with a small deviation), stable even for faint red pens on whiteboards.
  2. Highlighters (any colour): large areas that are clearly off-colour relative to the large-scale paper colour (half-page median) and not darker, with opening removing the strokes; patches of the same hue are merged into one colour code; black writing on a highlight is judged black by the highlight's hue. Highlighted areas and their light edges do not count as ink.
  3. Positional mapping (WP4.1) `positional_ink()`: the characters of the transcribed text are aligned with the line's OCR character sequence, and each OCR character gets a position proportionally within its word box → every transcribed word/inline formula has page coordinates (it can be located even when OCR misspells); words that cannot be located inherit the style shared by their left and right neighbours. This replaces the old colouring by approximate string matching.
  4. Boxes (WP4.3) `marks.detect_boxes()`: after splitting colours by the palette, find connected components whose pixels concentrate on the four sides of the bounding rectangle, with all four sides drawn (one side may be covered by writing in another colour), thin lines, and text inside; the output box colour is taken from the box line itself. A word/inline formula inside a box → `style.box`; a whole-line formula enclosed by a box → the formula item's `style.box`; only one side of "lhs = rhs" boxed → written as `\boxed{lhs} = rhs` and marked `box.part` (a coloured `\fcolorbox` in the PDF, an OMML `borderBox` in Word, `\boxed` in Markdown).
  5. Underlines (WP4.4) `marks.underlined()`: near the word's bottom line, covering ≥60% of the word's width, not extending to either side (excluding horizontal lines/separator lines/printed ruling), not inside a figure, not the top or bottom side of a box, not belonging to another word.
  6. Bold (WP4.5): `markdown_items()` no longer deletes `**…**`; the transcription's bold becomes `style.bold`; it is kept only when the stroke width (distance transform) is ≥ 1.25 times the page median (adopted only when both agree).
  7. Evaluation script fix: when a reference style text is a formula without `$`, it is compared after formula normalisation (before, two boxes could never match; no effect on the baseline, which has no boxes).
  8. Tests: `tests/test_ink_palette.py` (palette and snapping, colour cast + printed rules, highlighters of any colour, boxes/underlines/long horizontal lines, bold, positional colouring when OCR misspells, bold requiring consistent strokes, a box around one side of a formula). 118 pipeline and 9 web unit tests pass.
- **Results** (M2's transcription cache with `--render-only`, recognised text unchanged; `results/m3_styles.json`):

| Set | Colour accuracy | Coloured-word recall | Coloured-word precision | Style recall | CER |
|---|---|---|---|---|---|
| dev M2 → M3 | 0.974 → **0.994** | 0.41 → **0.86** | 1.00 → 1.00 | 2/8 → **8/8** | 0.111 → 0.111 |
| held-out M2 → M3 | 0.983 → 0.983 | 0.94 → 0.94 | 0.98 → 0.98 | 2/3 → 2/3 | 0.059 → 0.059 |

  dev per image: Lecture 26's cyan highlight + the green "Virtual address"; Circulation's two red boxes (the left one boxes only `∫_C F·n ds`); the Slice Rank whiteboard's red/blue writing 15/20, the black box `x+y+z=0_n`, the "no" underline.
- **Deviations/notes**: tuning looked only at dev; held-out was used only to confirm no regression (once midway the held-out coloured recall dropped to 0.92, caused by the general defect "words that cannot be located lose their colour"; after adding "inherit the neighbouring words' style" it recovered, with no tuning for the held-out images). Held-out h3 has 1 "If" underline that may be a false detection (it cannot be confirmed without a reference annotation), and h2's "Proof:" underline is not detected. When a black pen on a whiteboard locally leans blue, a few black words are still judged blue (e.g. `a∈A`), which colour alone cannot distinguish. In Word a formula box (`borderBox`) can only be black. The whole-page palette takes about 0.1–0.2 s/page.


### M6 Speed ✅ (target not fully reached)
- **Changes**:
  1. **Qwen no longer re-reads the focus crops** (`--verify-policy`, default `regions`): regions are still all re-read by Qwen, and focus crops use only GLM's result. On dev, Qwen's focus answers often spoiled a correct draft (e.g. `\log(3)`→`g(3)`); after removing them accuracy actually improved. There is also `selective` (body text where GLM and OCR agree and that has no formula is not re-read): no change on dev, but held-out WER 0.118→0.180 (OCR cannot see subscripts and misses content such as `Z_d`), so it is **not made the default**. `all` = the second round's behaviour.
  2. `--ocr-passes 1`: run OCR only once, on the enhanced image (the OCR stage roughly halves).
  3. `--verify-scale 1`: crops given to Qwen are no longer enlarged (GLM still enlarges to 1400 px). Qwen's time goes mainly into prefilling the image tokens (a 1354² crop is about 1800 tokens).
  4. `--fast` = `--ocr-passes 1 --verify-scale 1`.
  5. `max_tokens` set per request (focus 768; re-read = 1024 + 2×draft length, capped at 3072) to prevent runaway generation; measured on the cache, real output uses at most 31% of the cap.
  6. Paddle CPU threads 4 → `min(8, cores−2)`; `download_model.py` can optionally download PP-OCRv5 mobile det/rec.
  7. A resident VLM service `recognition/vlm_server.py` (Unix socket, models loaded only once), which the web app can turn on with `SNAP2NOTES_RESIDENT_VLM=1`.
  8. LaTeX automatic repair: supports the double subscript `\phi_1_{(i,j)}` written by the VLM (changed to `{\phi_1}_{(i,j)}`). Previously this case failed because the repair attempts ran out.
  9. Tests: `tests/test_speed.py` (crop scaling, re-read policy, token caps, the resident service loading the models only once), the double-subscript repair. 128 pipeline and 9 web unit tests pass.
- **Results**:
  - Speed, the same 3 images from the PLAN, cold start, empty transcription cache, total wall clock:

| Configuration | Total | OCR stage | fine layout | GLM | Qwen | Compile |
|---|---|---|---|---|---|---|
| M0 baseline | 216.8 s | 71.6 | – | 41.2 | 95.6 | – |
| M6 default | **189.3 s** (−13%) | 68.3 | 5.5 | 41.2 | 69.0 | 3.1 |
| M6 `--fast` | **138.0 s** (−36%) | 38.4 | 5.6 | 40.9 | 47.6 | 3.1 |
| `--fast` + resident service (second time) | 139.1 s | 38.8 | 5.4 | 48.8 | 39.9 | 3.7 |
| default + resident service | 196.5 s | 70.7 | 5.8 | 51.6 | 61.8 | 4.0 |

  - Accuracy (`results/m6_default.json`, `results/m6_fast.json`):

| Set / configuration | CER | WER | Formula match | Colour accuracy | Coloured recall | Layout errors |
|---|---|---|---|---|---|---|
| dev M0 | 0.111 | 0.099 | 66/98 | 0.974 | 0.41 | 8/9 |
| dev M3 | 0.111 | 0.099 | 66/98 | 0.994 | 0.86 | 0/9 |
| dev M6 default | **0.106** | 0.099 | **73/98** | 0.994 | 0.87 | 0/9 |
| dev M6 `--fast` | 0.106 | 0.028 | 70/98 | 0.993 | 0.85 | 1/9 |
| held-out M3 | 0.059 | 0.118 | 66/75 | 0.983 | 0.94 | 0/0 |
| held-out M6 default | 0.059 | 0.118 | 66/75 | 0.983 | 0.94 | 0/0 |
| held-out M6 `--fast` | 0.056 | 0.118 | 65/75 | 0.985 | 0.95 | 0/0 |

- **Deviations/notes**:
  - **≤90 s cold start and ≤45 s resident were not reached**. The default configuration puts accuracy first and only received speed-ups that do not lower accuracy (−13%); `--fast` reaches 138 s (−36%), with no accuracy regression compared with M0, but 3 fewer dev formulas than the M6 default and 1 extra layout error. The cause is that single-pass OCR misses lines, and two lines of Circulation are merged into one.
  - The resident service gives no gain on a 16 GB machine: with GLM + Qwen both resident, GLM actually got slower, probably from memory pressure; loading the models once takes only about 3–8 s. So the web app does not turn it on by default; it is an option.
  - Tried but not adopted:
    - Shrinking crops by handwriting line height (`--crop-line-height 56/72`): GLM/Qwen region time about −30–55%, but dev formulas 66→63/69 and CER up.
    - The mobile OCR detector: about 2.5 s/page, but it misses lines.
    - Measured, server detection itself takes about 4 s per page and recognition about 5 s.
  - Not done (left for later):
    - Overlapping the OCR and VLM pipelines (WP2.8, requires restructuring the process split between the OCR→content stages).
    - Cutting large regions into blocks (WP2.6).
    - Running only one layout model (WP2.3; fine layout is about 1.5 s per page, so the gain is small).
  - Commit: `45d3e26`.
  - The dev default results here were re-rendered with M3's OCR and transcription caches (the two OCR passes are identical to M3's, and the VLM output is deterministic); the `--fast` held-out is a full cold-start run.

### M7 Accuracy and the Qwen3-VL-8B evaluation ✅ (partly done)
- **Changes**:
  1. Re-read prompt (WP3.3): require keeping the source text's line breaks (one handwritten line corresponds to one output line; do not merge different questions), and warn that handwritten Greek letters and decimal points are easy to misread. dev CER 0.1062 → 0.1059, held-out unchanged (neutral, kept).
  2. **Qwen3-VL-8B 4bit**: `python download_model.py --model vlm-verifier-8b` (5.4 GB, `mlx-community/Qwen3-VL-8B-Instruct-4bit`); usage `pipeline.py --vlm-verifier models/Qwen3-VL-8B-Instruct-4bit`. During the download I found that it comes with 2 shards, but the repository keeps an old index listing 4 shards, which made `model_ready` judge it not ready, and before that it **silently did not re-read**. It is now judged by the local shards; in addition, an explicitly specified re-read model that is incomplete now raises an error directly.
  3. GLM↔re-read disagreement vote (a simplified version of WP3.2) `--second-verifier`: the two re-read models (4B, 8B) are compared line by line, and for lines that differ the side more consistent with the GLM draft is taken.
  4. The engine name in the formula records is changed to the re-read model actually used.
  5. Tests: the vote, the old shard index. All pipeline unit tests pass.
- **Results** (the same OCR and GLM caches as the M6 default, only the re-read model changed; `results/m7_4b_prompt.json`, `m7_8b.json`, `m7_vote.json`):

| Set / re-read model | CER | WER | Formula match | Colour accuracy | Arrows | Qwen re-read time |
|---|---|---|---|---|---|---|
| dev 4B (M7 default) | 0.106 | 0.099 | 73/98 | 0.994 | 0/4 | 120 s (24 regions) |
| dev **8B** | **0.095** | **0.031** | 73/98 | 0.994 | 1/4 | 212 s (×1.8) |
| dev 4B+8B vote | 0.111 | 0.102 | 73/98 | 0.994 | 0/4 | 120 + 212 s |
| held-out 4B | **0.059** | **0.118** | **66/75** | 0.983 | 5/6 | 152 s (54 regions) |
| held-out 8B | 0.069 | 0.143 | 65/75 | 0.983 | 5/6 | 260 s (×1.7) |
| held-out vote | 0.069 | 0.143 | 64/75 | 0.983 | 5/6 | – |

  - 8B is better on dev: the kernel page's sums and subscripts, `\phi_{1,i}`, `\sum_{i=1}^{d_1}` are all read correctly, and WER drops clearly. But it also has new errors, e.g. reading `\alpha_i` as `x_i`, `\vec i` as `\vec v`, and adding vertical bars to `F_3`. It is worse on held-out: it writes ①② as `\textcircled`, drops bullet points, adds extra spaces, and the CER of h3/h4 rises.
  - **Conclusion**: 8B is not consistently better, so as agreed it is **not made the default re-read model for now** and is kept as an option (`--vlm-verifier`). Whether to switch is for Sumana to decide: if dense formula homework pages like kernel matter more, 8B is clearly better.
  - The line-by-line vote: actually worse on dev (it changed only 2 places, and both were changed for the worse), not adopted. The reason is that the two models often break lines differently, so line-level alignment is too coarse.
- **Deviations/notes**:
  - The target errors `O(2.7551^n)`→`O(27751^n)`, the whiteboard's `x^\alpha y^\beta z^\gamma`→`x^n y^n z^n`, and `2^8` are **still not fixed** with both 4B and 8B; `\log(3)`→`g(3)` was fixed in M6 (the re-read no longer overrides focus).
  - The three-way focus vote (the full version aligned by token) and whiteboard lighting preprocessing (WP3.4) were not done; left for later.
  - Commit: `9ace8df`.
  - In not making 8B the default, the held-out regression was taken into account: held-out was used only to judge "whether there is a regression", and no parameter was tuned with it. Whether to adopt the line-by-line vote was decided by looking at dev only.

### M4 Arrows and margin annotations ✅
- **Changes**:
  1. `recognition/arrow_strokes.py` (new, WP4.6): find arrows from pixels.
     - Take the ink after removing printed rules, then remove the figure regions and the box outlines.
     - A connected component counts as text, and is excluded, if most of it falls inside OCR word boxes (words of 3 characters or more); OCR often reads ↓ as "V", so "words" of 1–2 characters do not count as text.
     - The remaining strokes are skeletonised and the two farthest endpoints taken. The end that is wider perpendicular to the shaft and has the endpoints of two V-shaped arms is the arrowhead.
     - Where the arrowhead and the shaft are drawn separately (Lecture 26's long curved arrow): find a small ">"-shaped connected component at one end of the curved shaft as the arrowhead.
     - Excluded: strokes outside the writing area (whiteboard frames, magnets), and strokes that mostly lie on text lines (underbraces, etc.).
     - Both ends snap to the nearest content item: look at the source line boxes first; for items without a line box in multi-line regions, first find the OCR line beside the endpoint, then the item that contains that line's text.
     - Output to the page-level `annotations`: `annotation_arrow{from,to,from_side,to_side,glyph,shape,bend,color}`.
     - When both ends fall between two parts of the same paragraph ("this means ↙ ∮…"), an arrow symbol of the same colour is inserted directly into the paragraph.
  2. PDF:
     - The connected items each get a TikZ coordinate (`remember picture`) at their start and end.
     - At the end of the page a zero-height overlay draws an arrow of the same colour: straight, or curved following the bend direction of the source stroke; an arrow between two vertically adjacent lines is drawn in the left margin.
     - When there are arrows, XeLaTeX compiles one extra time to read the positions.
     - Word / Markdown fall back to inline symbols: a direction arrow (↘ ↙ ↓ …) is added after the `from` item and before the `to` item; display formulas use commands such as `\searrow`.
  3. Margin annotations (WP4.7) `merge_margin_notes()`: short lines in the outer 30% of the page, two or more consecutive lines, at most 3 words per line, all in the same non-black colour, and in a colour different from the surrounding context, are merged into one `margin_note`. The PDF uses small text of the same colour, Markdown `<small>`, Word 9pt; for example Lecture 26's green "Virtual address".
  4. Evaluation script: page-level `annotations` also count as explicit arrow items.
  5. Tests: `tests/test_arrow_strokes.py` (direction symbols, arrows/arrow-less lines on synthetic images, snapping, TikZ anchors and drawing, Markdown/Word symbols, margin annotations merged and not merged). 137 pipeline and 9 web unit tests pass.
- **Results** (M7 default transcription cache with `--render-only`; `results/m4_arrows.json`):

| Set | Arrow recall | CER | Formula match | Colour accuracy | Layout errors |
|---|---|---|---|---|---|
| dev M7 → M4 | 0/4 → **3/4** | 0.1059 → 0.1076 | 73/98 → 73/98 | 0.994 → 0.994 | 0/9 → 0/9 |
| held-out M7 → M4 | 5/6 → 5/6 | 0.0588 → 0.0588 | 66/75 → 66/75 | 0.983 → 0.983 | 0/0 → 0/0 |

  The 3 arrows found on dev: Lecture 26's "1K byte mem ⟶ 2^10/2^6" (the arrowhead is drawn separately), Circulation's blue "this means ↙ ∮M dy − N ds" (within one paragraph, an inline symbol is inserted), and the red "a closed curve ↓ starts and ends".
- **Deviations/notes**:
  - The connecting line on the Kernel page has no arrowhead (it is just a curved line), and by design it is not recognised as an arrow.
  - CER rises slightly: the reference answers contain no arrow symbols, so the newly added ↘/↙ in the Markdown count as extra characters.
  - Thresholds were tuned only on dev; on held-out there are no new arrows and no false detections. During tuning the whiteboard's frame, magnets and an underbrace were all falsely detected at some point, and rules were added to exclude each, but the risk of false detections in scenes like whiteboards remains relatively high.
  - Commit: `f34a16a`.
  - In the PDF the arrow endpoints only reach the start or end of an item, not the exact word; if the two items fall on different PDF pages, the arrow is not drawn (not checked; a known limitation).

### M5 Figure vectorisation ✅ (two types: boxes + coordinate plots)
- **Changes**:
  1. `recognition/diagrams.py` (new, WP5; as planned the two types "box regularisation" and "coordinate plots" were done first, implemented as one file rather than the `recognition/diagrams/` package in the plan):
     - Ink: the palette ink with the whole page's printed rules removed (`page_lines()`: straight lines longer than 1/3 of the page).
     - **bitfield**: find boxes from straight strokes rather than connected components (boxes are often joined to text and ⇓ arrows). Pair a top and a bottom long horizontal line, which need vertical sides at both ends; the vertical sides are the outermost vertical strokes. An internal divider must be a continuous vertical stroke from the top side to the bottom side, straight, with no branches beside it (excluding the vertical strokes of the digit 6 and #), and the cells it creates must not be narrower than half a line height. Boxes in the same row get unified top and bottom sides. The text in the cells comes from OCR; when one OCR word crosses a divider ("VF#Page") it is cut in proportion to width, preferably at an uppercase letter or a symbol; a vertical stroke between boxes on two rows is a downward arrow (OCR often reads ⇓ as "V", and that word is removed).
     - **axes_plot**: Hough on the skeleton finds straight lines; short segments are merged first and then filtered by length. An endpoint shared by three or more long lines is the origin, and the long lines from the origin are the axes; the other straight lines are vectors: an endpoint shared by several vectors is the start, otherwise the end with wider ink (the arrowhead) decides. A vector's colour is the palette colour of the pixels on the line. After removing the straight lines and the arrowheads attached to shafts, if the largest remaining stroke encloses a hole, it is the closed curve: nearby break points are joined, the midline of the inner and outer contours is taken, and after low-frequency Fourier smoothing 24 control points are taken.
     - Handwritten labels (x, y, z, C, k, n, T) are **kept as small images of the original ink** (transparent background, original colour), not rewritten from OCR: OCR reads these labels mostly wrong (the z-axis arrow read as "个", "y" read as "→り").
     - **Self-check**: draw the scene back onto a canvas and compare with the original ink. The mean distance from the drawn lines to the ink ≤ 2.5 stroke widths, the proportion of non-text ink explained ≥ 60%, and the part of a coordinate plot kept as original ink ≤ 40%; if not met, fall back to the screenshot, with the reason written into the item's `vector_check`.
  2. `export/scene_export.py` (new): one scene, three outputs. The PDF uses TikZ (the same width as the original screenshot; `plot[smooth cycle]` draws the curve); SVG is generated by hand; PNG is drawn with PIL at 4× resolution (Arial), for Word and Markdown. The matplotlib from the plan was not used (it is not in the environment).
  3. `recognition/vlm_content.py`: figure regions are vectorised first; on success the item is `{'kind':'diagram','diagram_type','scene','path'(PNG),'svg','raster'(original screenshot)}`, and on failure it stays `figure`. Cleaning `figures/` keeps the SVGs and the small label images. LaTeX loads tikz when there is a diagram; Markdown inserts the PNG; Word already inserts the image from `path`.
  4. Tests: `tests/test_diagrams.py` (a synthetic box figure: two boxes with one divider each, text in the cells, a ⇓ arrow; a word crossing a divider is cut; a synthetic coordinate plot: three axes, a closed curve, labels kept; scribbles are not vectorised; printed rules removed; TikZ/SVG/PNG/LaTeX/Markdown export). 143 pipeline and 9 web unit tests pass.
- **Results** (M4 transcription cache with `--render-only`; `results/m5_diagrams.json`):

| Set | Vectorised figures | CER | WER | Formula match | Arrows | Layout errors |
|---|---|---|---|---|---|---|
| dev M4 → M5 | 0/4 → **4/4** | 0.1076 → 0.1076 | 0.0994 → 0.0994 | 73/98 → 73/98 | 3/4 → 3/4 | 0/9 → 0/9 |
| held-out M4 → M5 | 0/0 → 0/0 | 0.0588 → 0.0588 | 0.118 → 0.118 | 66/75 → 66/75 | 5/6 → 5/6 | 0/0 → 0/0 |

  The 4 dev figures: Lecture 26's three box figures (VF#|Page ⇓ PF|Page; 7|6; 8|9 under VA=17, 5|9 under 14) all become neat boxes; the Circulation coordinate plot is redrawn as three axes, red/blue/black vectors and a smooth closed curve. Vectorising each figure takes about 0.03 seconds.
- **Deviations/notes**:
  - There are no figures in held-out, so **vectorisation has not been tested independently**: the thresholds and rules were tuned on these 4 dev figures, and the risk of misrecognition/missed recognition is controlled only by the synthetic-image unit tests and the self-check fallback.
  - The text in the box cells comes straight from OCR: Lecture 26's "Virtual" is read by OCR as "Vintual", and the vector figure keeps this error (the screenshot did not have this problem). The VLM transcription could be used to proofread it; not done this round.
  - The coordinate-plot labels are small images of the original ink, not editable text; the red k's arrow and label are very close, and part of the arrowhead stays in the label image.
  - The small direction arrows on the curve are smoothed away (the plan meant to draw them back with `decorations.markings`; not done).
  - In Word the box figures are high-resolution PNGs, not the Word tables of the plan; general geometric figures (`shapes`) were not done. These items go into the report's Future Work.
  - Commit: `432dbe8`.

### M8 Wrap-up ✅
- **Changes**:
  1. Full unit tests: all 143 pipeline and 9 web tests pass.
  2. README: the root README adds the usage of Word export, styles/arrows/margin annotations, figure vectorisation, `--fast` and the 8B re-read model; `pipeline/README.md` adds the speed/accuracy options and the resident service, and links the V6 record and the iteration-3 evaluation set.
  3. `pipeline/development_history/06-faithful-notes.md` (English, consistent with the previous five): the evaluation-set description, each milestone's changes and commit, the before/after tables for report section 5.3 (quality, speed, 4B/8B), limitations.
- **Before/after for report section 5.3** (M0 baseline → this round's final default configuration):

| Metric | dev before | dev after | held-out before | held-out after |
|---|---|---|---|---|
| CER | 0.111 | 0.108 | 0.059 | 0.059 |
| WER | 0.099 | 0.099 | 0.118 | 0.118 |
| Formula exact match | 66/98 | **73/98** | 66/75 | 66/75 |
| Colour accuracy | 0.974 | **0.994** | 0.985 | 0.983 |
| Coloured-word recall | 0.41 | **0.87** | 0.95 | 0.94 |
| Highlights/boxes/underlines/separator lines | 0/8 | **8/8** | 2/3 | 2/3 |
| Annotation arrows | 0/4 | **3/4** | 5/6 | 5/6 |
| Vectorised figures | 0/4 | **4/4** | – | – |
| PDF layout errors | 8/9 | **0/9** | 0/0 | 0/0 |
| Total cold-start time for 3 images | 216.8 s | 189.3 s (`--fast` 138.0 s) | | |

- **Deviations/notes**:
  - Accuracy on held-out did not improve; it only did not regress (the small drops in colour accuracy 0.985→0.983 and coloured recall 0.95→0.94 appeared in M1 and are recorded in M1's table, but the cause was not tracked down separately). The gains on dev all include an element of tuning; the report should use held-out as the main evidence, preferably adding 3–5 brand-new photos.
  - The speed target (≤90 s) was not reached.
  - Commit: `11f6a5a`.

### Real-scene validation: an expanded held-out set, choosing the default model, targeted fixes ✅
- **Data sets** (`pipeline/evaluation/iter3/`; reference answers generated by `make_references.py`; the evaluation aggregates by set):
  - **dev (5 images)**: data/2.jpg, 3.jpg, 5.jpg, 6.jpg + the complexity screenshot. All tuning in this round is based on this set, which is used only to check "whether there is a regression".
  - **held-out (h1–h6, 5 images counted by reference answers)**: data/test1.jpg=h2, test2.png=h5, test3.png=h3, plus three online classroom board photos h1/h4/h6. Never used for tuning in this round.
  - **local (2 images)**: data/1.jpg (a projected slide, the binomial theorem), data/4.jpg (a whiteboard in dark blue pen, arbitrage). Not used in this round, but they served as examples in early iterations, so they count as a separate set.
  - **external (7 images) + frozen (4 images)**: 11 openly licensed real photos chosen from Wikimedia Commons (blackboards, whiteboards, homework sheets, notebooks); sources/authors/licences are in `external/SOURCES.md`, and the reference answers were written by hand one by one.
    - 4 of them were fixed in advance by the sha256 of the file name as **frozen**: e05 physics whiteboard, e07 Swedish list, e09 laser blackboard, e10 calculus homework. During the fixes only the 7 external images were looked at; the frozen outputs were evaluated only once, at the very end.
  - In total **18** held-out images (heldout_all), excluding dev.
- **Changes** (only from the failure analysis of held-out/local/external; the rules are all general):
  1. **Dark blue pen in low light recognised as black** (`ink_palette.py`): the stroke edges are photographed grey, and the mode of the page's ink is close to neutral. The new rule looks at the darkest 10% and 25% of the stroke pixels: when both lean blue-violet (hue 200°–330°, chroma ≥12) and the paper itself does not lean blue, the page's "black" is output in this pen's colour. Only blue-violet is trusted because warm or greenish casts usually come from the paper, the blackboard or the lighting. Neither dev nor the other held-out pages trigger it.
  2. **Figure labels proofread with the whole page's VLM vocabulary** (`diagrams.py`): the writing in the boxes was read only by OCR. A word of ≥5 letters that is not in the page's vocabulary and differs by one character from exactly one word in the vocabulary is changed to that word, keeping its case. On dev, "Vintual" thereby becomes "Virtual".
  3. **A whole whiteboard treated as one "image"** (`vlm_content.py`): a whiteboard/homework sheet photographed from afar gets marked by the layout model as one large image box, and the whole page ends up as a single screenshot. The large-box rule is now the same as for figure blocks: when the area exceeds 25% of the page and there are more than 5 OCR lines in the box, it is processed as text.
  4. **One crop returning an empty result interrupts the whole run**: an empty result is now handled as an empty region, and the re-read keeps the draft.
  - 3 new unit tests (plus 1 resident-service test that is skipped on systems without Unix sockets); 146 pipeline tests in total, and all web tests pass.
- **Before and after the fixes** (the same OCR/VLM cache re-rendered with `--render-only` using the pre-fix code `2a248ba` and the post-fix code; 4B default configuration):

| Set (images) | CER before→after | WER before→after | Formula exact match before→after | Coloured-word recall before→after |
|---|---|---|---|---|
| dev (5) | 0.108 → 0.108 | 0.099 → 0.099 | 73/98 → 73/98 | 0.87 → 0.87 |
| held-out h (5) | 0.059 → 0.059 | 0.118 → 0.118 | 66/75 → 66/75 | 0.94 → 0.94 |
| local (2) | 0.079 → 0.079 | 0.299 → 0.299 | 9/14 → 9/14 | **0.00 → 0.94** (44/47) |
| external (7) | 0.444 → **0.373** | 0.537 → 0.522 | 54/84 → **56/84** | 0.73 → 0.73 |
| **frozen (4, scored once)** | 0.738 → **0.525** | 0.664 → 0.596 | 0/25 → **16/25** | 0/0 → 0/75* |
| Held-out total (18) | 0.329 → **0.266** | 0.416 → 0.399 | 129/198 → **147/198** | 0.69 → 0.67* |

  - dev did not regress: all metrics unchanged, and arrows 3/4, vector figures 4/4, layout errors 0/9 also unchanged.
  - \* frozen's e10 (blue ballpoint on lined paper) was a screenshot of the whole page before the fix, with no comparable colour; after the fix the text comes out (CER 1.00→0.06, formulas 0/18→16/18), but the blue pen is still recognised as black (0/75). This is a new problem exposed on frozen; as agreed it is not adjusted for in this round, so the total coloured recall drops slightly.
- **4B versus 8B** (post-fix code, the same cache):

| Set (images) | CER 4B / 8B | WER 4B / 8B | Formulas 4B / 8B | Coloured recall 4B / 8B |
|---|---|---|---|---|
| held-out h (5) | **0.059** / 0.069 | **0.118** / 0.143 | **66** / 65 (/75) | 0.94 / 0.94 |
| local (2) | 0.079 / **0.065** | 0.299 / **0.276** | 9 / 9 (/14) | 0.94 / 0.94 |
| external (7) | 0.373 / **0.370** | 0.522 / 0.522 | 56 / **58** (/84) | **0.73** / 0.71 |
| frozen (4) | **0.525** / 0.545 | **0.596** / 1.269 | 16 / 16 (/25) | 0 / 0 |
| Held-out total (18) | **0.266** / 0.270 | **0.399** / 0.515 | 147 / **148** (/198) | **0.668** / 0.663 |

  - Speed: this round's 4B/8B runs ran concurrently with other jobs and shared the draft cache, so the times are not comparable and are not used as evidence. The held-out data measured separately in M7 stand: 4B about 28 s/page, 8B about 46 s/page.
- **Default model decision: keep Qwen3-VL-4B**.
  - On the 18 held-out images the two are essentially tied: 4B has the better CER (0.266 vs 0.270) and WER, 8B gets 1 more formula right (148 vs 147). By the rule "held-out total CER + formula match" each wins one, so other factors were considered:
    - 4B has the better CER on both the old held-out set and frozen;
    - 8B produced a long repeated output on frozen's e10 (WER 9.6);
    - 8B is about 18 seconds slower per page.
  - 8B stays an option (`--vlm-verifier models/Qwen3-VL-8B-Instruct-4bit`).
- **Limitations**:
  - Real photos are still much harder than classroom screenshots: external CER 0.37, frozen 0.53, while held-out h is only 0.06. The main problems:
    - chalk writing on blackboards (e01/e02/e09), where both OCR and layout detection are weak;
    - a cluttered whiteboard (e03) whose regions are cut into pieces, with the order of the problems scrambled and some calculations missed;
    - the writing in a Venn diagram (e08) left inside the image screenshot;
    - blue ballpoint on lined paper still recognised as black (e10).
  - No new progress on the known decimal-point, Greek-letter and superscript errors (`2.7551`, `α/β/γ`, `2^8`). In held-out h4, `7^3` being read as `7 3` is the same kind of problem: the GLM draft writes multi-digit numbers as digits separated by spaces, which text alone cannot distinguish; it requires looking at the image geometry.
  - The external photos have only one hand-written reference answer each, and the sample is small (7+4 images); a single image can noticeably change the total numbers.
  - History rewrite: at Sumana's request, the commits after c56d89a had their attribution lines removed and were force-pushed; the commit hashes in this file and in the V6 record have been updated to the new hashes.
  - Commits: `4512e16` (data sets), `756c7d9` (fixes 1–2), `d02e41d` (fixes 3–4), `ac1a40d` (this section's record).

---

# Iteration 4 Fourth-round optimisation plan (accuracy and visual fidelity)

> Status: confirmed by Sumana (12/7), in progress. The delivery notes for each milestone are in section 4.7.
> Basis: an item-by-item comparison of the original images data/2.jpg, 3.jpg, 5.jpg with the notes.pdf generated by main (fa8d1ad), and a read-only review of the current code.

## 4.0 Goals and acceptance
- **Accuracy is the first goal** (detailed metrics and methods in 4.6). Code slimming (WP13) is a secondary goal.
- The item-by-item checklist for the three sample images (about 30 items, see 4.3) all passes: colours, highlights, box colours, heading levels, arrow start and end points, figure concurrency, side-by-side layout and indentation.
- The 18-image held-out set: CER, formula match, coloured-word recall, styles, arrows and layout **do not regress**; the new "pen-colour identity accuracy" ≥ 0.9.
- Scored only once on a **new** frozen set (the previous frozen set has already been used; see 4.5).
- Production code (excluding tests and evaluation) slimmed from about 10.9k lines to about 8.5–9k lines, with all unit tests passing.

## 4.1 Current problems and root causes
| # | Symptom (compared with the original image) | Root cause |
|---|---|---|
| 1 | The whiteboard's red writing looks brown (864F50 / A62B30), and the red box looks like a black box | The palette outputs the **raw RGB median** of the strongest 40% of stroke pixels, without using the flat-fielded colour and without mapping to "the pen's identity". Glare and thin strokes pull the colour towards grey |
| 2 | The whiteboard's blue writing (slice rank, etc.) is rendered grey-black (404250), and "c_a ≠ 0" is grey too | Same as above; in addition dark blue and black are very close in the a/b plane and are not separated adaptively on the b* channel |
| 3 | The box around "x+y+z=0_n" on the whiteboard is black | Too few border pixels, so the median a/b falls into the black cluster, and there is no fallback rule |
| 4 | Highlight colours deviate from the original, and some highlights are missed | The highlight colour is the median of the raw pixels; opening eats thin or partial highlights; the light blue highlight on the whiteboard is too close to the background |
| 5 | Titles and sections lack hierarchy (the whiteboard's large title, coloured section names such as Q/Def/Diagonal Lemma) | Bold is kept only when the VLM outputs ** and the stroke width is ≥ 1.25 times at the same time; heading levels are not measured from character height; font size is not modelled |
| 6 | The blue "this means" arrow becomes a small inline ↙ | The arrow's tail and head snapped to the **same** item, so it was treated as an inline symbol |
| 7 | The ↓ between the blue writing and the red writing is drawn as a curly bracket | The curvature is estimated from the skeleton's deviation, and hand tremor is taken as a large arc (bend 0.42 → bend right=60); there is no "straighten it if it is close to a straight line" judgement |
| 8 | The arrows are drawn in the wrong place (the VA→fraction one starts to the left of the text) | The TikZ overlay is anchored at the item's start and shifted left by 0.3em, without using the real tail/head geometry |
| 9 | In the Circulation figure the red k, blue T and black n do not start from the same point | Each vector's tail is taken from its own stroke's endpoint and is never snapped to the same point on the curve |
| 10 | The small direction arrows on curve C are lost | The closed curve is refitted with order-6 Fourier terms, smoothing the small arrows away as noise; the direction marks are not detected as separate elements |
| 11 | The coordinate-plot labels (x, y, z, C, k, n, T) are handwriting screenshots | By design the ink blobs are kept because label OCR is unreliable; the VLM is not used to read the small labels |
| 12 | The [7\|6] box and the fraction 2^10/2^6 are stacked vertically; the box is too wide | "Figure + formula" on the same source line are not combined side by side; bitfield cell widths do not follow the original proportions |
| 13 | "How many entries in the page table?" looks centred | Indentation is converted from the source x proportion into hspace (about 0.3 of the line width) |
| 14 | "c_a ≠ 0." is pushed to the far right | In the original it is written to the right of the display formula, as a continuation of that line, but it is treated as a new line indented by its source x |
| 15 | "Note that in F3: 1−t² = {cases} ⇒ …" is broken in the PDF, and the small T(x,y,z) above ⇒ is lost | It is one paragraph in the IR, but cases written in an inline formula in a narrow column causes a line break; the writing stacked above ⇒ is not recognised (it should be \overset) |
| 16 | 2^8 is still recognised as 2; x^α y^β z^γ, \|α\| and 2.7551 are still wrong | The superscript probe was not triggered this time; Greek letters and decimal points have no dedicated glyph-level re-check; variables on the same page have no consistency check |
| 17 | \|A\| = … ≤ sr(T) / ≤ 3N = … are not aligned, and the underbrace N is lost | Consecutive lines beginning with a relation symbol are not merged into aligned; underbraces are not recognised |

## 4.2 Work packages

### WP7 Colour: from "pixel colour" to "the pen's identity"
1. The palette clusters on the **flat-fielded image**, and each cluster is assigned a pen identity (black, blue, red, green, purple, orange or custom), with the identity and a confidence as output.
2. When rendering, identities map to a set of clear standard colours (e.g. red C62828, blue 1E5BC6, green 2E7D32, black 111111). Keep a `--color-mode source` option that can output colours close to the photo's original.
3. Blue/black separation: on the b* channel of the flat-fielded Lab, adaptively split the page's ink with a two-class Gaussian mixture, putting dark blue whiteboard markers into blue.
4. In-line colour changes: segment the stroke colour as a sequence along the line's x direction, find the colour change points, and colour by character range instead of by whole-word vote (mixed-colour words no longer fall back to black).
5. Box colour: classify the border pixels with the same set of identities; when there are too few pixels, fall back to the colour of the text inside the box or of neighbouring strokes.
6. Highlights: sample and map to standard highlighter colours (cyan, yellow, pink, green, blue), supporting partial highlights (by character range); light highlights on whiteboards are detected by contrast with the local background instead.
7. Principle: at low confidence keep black; better not to colour than to colour wrongly.

### WP8 Font weight, font size and heading levels
1. Measure each line's character height (x-height) and stroke width, and cluster them into three levels: large title, section heading, body text. The large red title on the whiteboard is rendered as \Large bold.
2. Coloured phrases at the start of a line ("Q (Cap Set Problem).", "Def (Slice Rank)", "Diagonal Lemma.") are recognised as inline section labels and rendered in bold of the same colour.
3. The bold decision changes to "the VLM's ** or the stroke width, whichever has strong evidence", recording the evidence source for evaluation.
4. Word export uses the same hierarchy (heading styles and font sizes).

### WP9 Redo the arrows
1. Keep only the one arrow_strokes detector, and delete the old annotation_arrows.py.
2. Shape: extract the main polyline from the skeleton and first fit a straight line with RANSAC, **straightening** it when the residual is below a threshold; otherwise fit a single circular arc, taking the measured bend angle with an upper limit (about 30°).
3. Anchoring: the tail and the head each snap to "the closest boundary point on the nearest content element". The tail and the head must not fall on the same element; if they do, the head keeps searching outward for the second-nearest element (e.g. "this means" → the red-boxed formula).
4. Rendering: the PDF draws a TikZ overlay arrow between the real tail point and head point (e.g. the midpoint of the boxed formula's left side), with the same colour and line style as the original pen; an inline symbol is used only when both ends are on the same line and less than two character widths apart. Word and Markdown still use inline symbols (per the confirmed decision).
5. Acceptance: this means ↔ the red-boxed formula, the straight ↓ from the blue writing to the red writing, and the long arc arrow from the VA box → the fraction are all three correct.

### WP10 Redrawing figures
1. **Concurrency constraint**: in an axes_plot, cluster the tails of all vectors together with the coordinate origin and the nearest point on the curve (radius about 3% of the figure width). Tails in the same cluster snap to the same point, which is projected onto the fitted curve, and a solid black dot is drawn there. The red k, blue T and black n will start from the same point on the curve.
2. **Curve direction marks**: before the Fourier fit, first detect the small V-shaped arrows on the curve (skeleton branches), record their position and direction, and add them back with decorations.markings when rendering.
3. **Vectorising labels**: hand the small label images to the VLM to read as LaTeX (\vec{k}, x, y, z, C), then compare with OCR. High-confidence ones are typeset as maths text of the same colour; low-confidence ones keep the ink.
4. **New flow type**: a whole figure made of boxes + arrows (VF#|Page ⇓ PF#|Page) becomes one scene, with ⇓ as a double-line arrow.
5. Bitfield cell widths follow the original proportions, avoiding boxes as wide as [7|6].
6. Keep the self-check, falling back to the original screenshot on failure.

### WP11 Layout 2.0
1. **Side by side on the same line**: "figure + formula or text" on the same source line ([7|6] and 2^10/2^6; the 8|9 box and "How many entries…") are combined into one side-by-side line, with two minipages allotted in proportion to the source widths.
2. **Indentation levels**: quantise the source x offset into indentation levels 0 to 3 (about 1.5em per level), no longer a proportional hspace, to avoid looking centred. Only headings and clearly centred stand-alone formulas are centred.
3. **End-of-line continuation**: a short fragment written to the right of a display formula (e.g. "c_a ≠ 0.") is attached to the right of that formula (\quad plus text), not started on a new line.
4. **Narrow-column structure**: lines containing large structures such as cases or matrices become stand-alone display formula blocks, keeping the whole line "Note that in F3: …" intact. The small writing above ⇒ is recognised as \overset.
5. **Alignment chains**: consecutive lines beginning with relation symbols such as = or ≤ are merged into an aligned environment, aligned on the relation symbols.
6. Recognise underbraces and the annotation below them (N).

### WP12 Accuracy
1. **Glyph-level re-checks**:
   - superscripts: a small connected component in the upper part of an OCR word box always triggers the superscript probe, no longer depending on page orientation or topology special cases (for 2^8);
   - Greek letters: for easily confused glyphs such as a/α, n/η, r/γ, B/β, ask Qwen a two-choice question instead of letting it rewrite the whole passage;
   - decimal points: a dot-like connected component inside a digit string triggers a re-check (for 2.7551).
2. **In-page consistency**: when |α|+|β|+|γ| appears on the same page, the exponents in x^? y^? z^? should agree with it; the set of variables is used to check and correct contradictions across items.
3. **Constrained re-reading**: when Qwen re-reads, it only chooses on the tokens that disagree with the GLM draft, reducing the new errors introduced by rewriting whole passages.
4. **Blackboard chalk**: add a dedicated preprocessing path of inversion + local contrast enhancement.
5. **Partitioning cluttered whiteboards**: cut regions using separator lines, large blank areas and colour changes, avoiding fragmentation and scrambled order.

### WP13 Code slimming and restructuring (secondary: refactor only where it helps accuracy and maintenance)
1. **Delete** (used by neither the content path nor the web app):
   - diagnostic export: `--pdf-mode diagnostic`, find_pdf_python, build_review, review_template.html, the diagnostic branch of save_assets, export/pdf_export.py (reportlab);
   - alternative OCR: ocr/ocr_ensemble.py, vision_ocr.m, build_native.sh, the tesseract option;
   - apply_corrections / `--corrections`;
   - the old evaluation scripts evaluate.py, evaluate_text.py (superseded by the iter3 evaluation);
   - recognition/annotation_arrows.py (duplicates arrow_strokes);
   - InkRegion's old path that does not go through the palette (color, separated_colors, leading_color);
   - the old block-assembly helper functions in pipeline.py (delete after confirming that fine-grained planning covers them).
2. **Merge duplicates**: unify the BLACK constant and geometry tools such as overlap/area/clip into one geometry module; merge the two Hough line detectors into one.
3. **Reorganise into a package** `pipeline/snap2notes/`:
   - ingest (OCR, layout) → plan (regions, probes) → transcribe (worker, prompts, parsing) → style (palette, frames, arrows) → figures (bitfield, axes, flow) → layout (lines, sections) → export (latex, docx, md, scene);
   - one pure-function interface per stage, sharing one PageContext object, with the CLI only orchestrating;
   - split vlm_content.py (774 lines) into 4 modules, remove multiple statements per line, add type annotations.
4. Keep old-cache compatibility (note_ir upgrade) for one more version, marked for deletion.
5. **Safety net**: before refactoring, add "golden output" snapshot tests (content.json and key tex fragments) for the 3 sample images and the dev set; during the refactor the output must stay identical, and only then are functional changes made.

## 4.3 Expanding the evaluation
- New metrics: pen-colour identity accuracy (per word), highlight colour, box colour, correct arrow endpoint association, figure concurrency and direction marks, indentation level error, side-by-side combination, the number of wrong centrings.
- The item-by-item checklist for the 3 sample images (about 30 items) goes in `pipeline/evaluation/iter4/checklist.md`, run at every milestone.
- Find another 4 new photos from openly licensed sources as a new frozen set, scored only once at the end of this round.

## 4.4 Milestones (execution order, accuracy first)
| Stage | Content | Acceptance | Status |
|---|---|---|---|
| N0 | New frozen set and expanded held-out set, new metrics, error classification report, snapshot tests, baseline; delete the confirmed old features (without affecting the output) | Complete baseline table + error type statistics; snapshots unchanged | ✅ |
| N1 | Formula recognition (4.6-A, WP12) | Held-out formula exact match ≥ 90%, dev ≥ 85%, no single image regresses | ⚠️ Partly (not met) |
| N2 | Colour recognition (4.6-C, WP7) | Pen-colour identity accuracy ≥ 0.96, miscolouring ≤ 1.5%, coloured-word recall ≥ 0.92 | ⚠️ Identity accuracy and miscolouring met; recall 0.898 not met |
| N3 | Text and font recognition (4.6-B, WP8) | Held-out CER ≤ 0.15, external photos CER ≤ 0.20; heading/bold levels correct | ⚠️ Partly (CER not met) |
| N4 | Arrows (WP9) | The start and end points and shapes of the 3 key arrows are correct | ⚠️ Partly (dev arrows still 3/4) |
| N5 | Figures (WP10) | Three vectors concurrent, direction marks, vectorised labels, flow figures | ⚠️ Concurrency and labels ✅; direction marks and flow figures not done |
| N6 | Layout (WP11) | Side-by-side combination, indentation levels, c_a≠0 put in place, alignment chains | ❌ Worse after an attempt, reverted |
| N7 | Finishing the restructuring (WP13; modules touched in N1–N6 are tidied as they are changed, only the remainder is done here) | Snapshots unchanged, all tests pass | ✅ |
| N8 | Full evaluation (the new frozen set scored only once), PLAN update, push | Before/after table written into section 4.7 | ✅ |

After each stage: all unit tests pass, the held-out set does not regress, commit locally on main (without any attribution), and mark ✅ with brief delivery notes in the 4.4 table and section 4.7. After all milestones are complete, push to GitHub once.

## 4.5 Confirmed (12/7)
1. Colour: render in clear standard colours by the pen's identity (`--color-mode source` only as an option).
2. Old features may be deleted: the diagnostic PDF mode, ensemble/vision/tesseract OCR, manual correction files.
3. The new frozen set uses openly licensed photos found online, covering as many different situations as possible (see 4.6-E), scored only once at the end of this round.
4. **The top priority of this round is a large improvement in accuracy**, especially colour recognition, text and font recognition, and formula recognition. Code slimming serves only accuracy and maintainability, not slimming for its own sake.

## 4.6 Accuracy improvement programme (the top priority of this round)

**Targets** (on 12/7 the acceptance standards were raised overall at Sumana's request; reported separately on the expanded held-out set and the new frozen set; these are target values, the final word is the measured result, recorded truthfully):
| Metric | Current (4B, 18-image held-out set) | Target |
|---|---|---|
| Formula exact match | 147/198 (74%) | ≥ 90% (raised on 12/7, originally 85%) |
| CER (all) | 0.266 | ≤ 0.15 (originally 0.18) |
| CER (external real photos) | about 0.37 | ≤ 0.20 (originally 0.25) |
| Pen-colour identity accuracy (per word) | New metric | ≥ 0.96, miscolouring ≤ 1.5%, coloured-word recall ≥ 0.92 |
| Style F1 (bold, headings, highlights, boxes, underlines) | New metric | ≥ 0.90 |

**Hard acceptance criteria (raised on 12/7, replacing the looser targets in the table above)**:
- The 18 non-development photos (heldout_all): CER ≤ 0.15 (baseline 0.266); formula exact match ≥ 175/198 (88%); coloured-word recall ≥ 0.90.
- The external photo set: CER ≤ 0.20.
- Held-out set h1–h5: CER ≤ 0.04, formulas ≥ 70/75.
- dev: formulas ≥ 90/98, with no fidelity regression (styles 8/8, arrows ≥ 4/4, layout errors 0).
- frozen2 (new web photos, scored only once at N8): report truthfully, target CER ≤ 0.25, formulas ≥ 75%.
- Blue ballpoint on lined paper must be judged blue.
- Priority of means: model-level formula and text accuracy (multiple candidates, choosing the best by render comparison, line-by-line re-reading, chalk preprocessing, dedicated re-checks of super/subscripts/Greek letters/tensor indices/decimal points, calibration of the pen-colour classifier) takes precedence over small rules; accuracy takes precedence over speed, but the time is reported. Items not met are listed truthfully at N8.

### A. Formula recognition
1. **Multiple candidates + choosing the best by render comparison**: the GLM draft, the Qwen re-read and the focus re-read (and A4's extra model) each give a LaTeX candidate. Render each candidate to an image and compare its structural similarity with the original ink (stroke distribution, connected-component layout, super/subscript positions), choosing the one most like the original. Decide by image evidence, not just the model's text.
2. **Structural checks**: bracket pairing, super/subscript levels, integral limits, fraction depth and matrix row/column counts must all agree with the connected-component layout in the pixels; a mismatch triggers a local re-read.
3. **Glyph-level re-checks**: superscripts (2^8), Greek letters (α/a, β/B, γ/r, η/n), decimal points (2.7551), primes and subscripts each get a targeted two-choice re-check on a small image (WP12-1).
4. **A stronger arbitration model**: survey the latest local open-source formula and handwriting recognition models (e.g. a newer Qwen-VL, formula-specific models), arbitrating only on disagreeing tokens. Measure on the evaluation set first and enable only if accuracy is higher; the time is acceptable (per the earlier decision, accuracy first).
5. **Resolution adaptation**: enlarge small writing to a uniform target character height (about 32–40 px) according to the measured character height before recognition, avoiding lost superscripts in small writing photographed from afar.
6. **In-page consistency**: the set of variables on the same page and formulas already seen (such as |α|+|β|+|γ|) are used to check and correct other items (WP12-2).

### B. Text and font recognition
1. **Line-by-line recognition**: cut large regions by line into single lines or a few lines before sending them to the VLM, reducing dropped characters, crossed lines and scrambled order (the main source of errors in large whiteboard columns).
2. **Multi-view voting**: recognise once each on the original colour image, the flat-fielded image and the inverted image (blackboards), voting after character alignment; then a focus re-read where they disagree.
3. **In-page vocabulary correction**: build a vocabulary from the words the VLM reads on the whole page and common course terms, and make constrained corrections of low-confidence words (e.g. Vintual → Virtual), effective only when the glyphs are similar.
4. **Font attributes**: character height, stroke width and colour together determine heading levels, bold and section labels (WP8), evaluated separately.
5. **Constrained re-reading**: Qwen only chooses on the tokens that disagree with GLM, without rewriting whole passages (WP12-3).

### C. Colour recognition
1. **Correct first, then classify**: flat-field + white balance (with the paper or the whiteboard as the white point) and glare removal, then judge the colour.
2. **Judge by stroke**: assign colours per connected component or stroke, then map them to character ranges; colour change points within a line are determined by stroke boundaries.
3. **Pen identity classifier**: in the corrected Lab space, judge black, blue, red, green, purple and orange with rules + a lightweight classifier (of the logistic regression kind); calibrate only with the dev set and synthetic data, never touching the held-out and frozen sets.
4. **Calibration with synthetic data**: synthesise pen writing of different colours on clean pages, overlaid with uneven lighting, glare, JPEG compression and blur, to calibrate the thresholds, especially the boundaries between dark blue and black, and dark red and brown.
5. **Highlights and boxes**: map highlight colours to standard highlighter colours, supporting partial highlights; judge the box colour from the border strokes, falling back to the colour of the text in the box when there are too few pixels (WP7).
6. **Colour confusion matrix**: the evaluation outputs a per-word colour confusion matrix (truth × prediction), and every change looks at which pair of colours is being confused.

### D. An evaluation-driven way of working
- Every change must quantify its before/after effect on the held-out set; changes without improvement or with a regression are not merged.
- The evaluation automatically outputs an error classification report: superscripts, subscripts, Greek letters, decimal points, missing characters, extra characters, crossed lines, colour confusion, missed styles, sorted by number of occurrences, to decide which kind to fix first next.
- The dev set is used for tuning; the held-out set is looked at only for aggregate metrics; the frozen set is scored only once at N8.

### E. New test data (found online, openly licensed)
- A new frozen set of about 10–12 images and an expanded non-frozen held-out set of about 10 images, with sources and licences recorded in SOURCES.md.
- Cover as much as possible: blackboard chalk (white and coloured); whiteboard glare and backlighting; blue, black and red ballpoint on lined and squared paper; multi-colour highlighters; tablet or iPad handwriting screenshots; tilted, perspective and low-light shots; board writing in two columns and in several blocks; notes with coordinate plots, flowcharts and tables; mixed Chinese and English; lots of formulas (integrals, matrices, sums, Greek letters, super- and subscripts).
- Write a reference answer for each: text, formulas, per-word colour, styles, arrows, figure types, layout sections.

## 4.7 Progress record (delivery notes for each milestone)

**Delivery notes (all committed locally on main, pushed once at the end; commits carry no attribution)**
- N0 ✅ `6eae007`: the iter4 new photos (6 web, 6 frozen2; another 2 for which no reliable reference answer could be written were dropped before processing, see SOURCES.md), reference answers, the pen-colour confusion matrix, the miscolouring rate, error type statistics; deleted the diagnostic PDF mode, ensemble/vision/tesseract OCR, manual correction files and the old evaluation scripts.
- N2 `85a6cbb`: after white balance, render standard colours by the pen's identity (`--color-mode source` keeps the original colours), and highlighters map to standard highlighter colours; dev reference fix (the bottom two lines of the slice-rank whiteboard are red), so dev coloured words go from 20 to 30. `ce4fdb0`: the blue/purple hue boundary at 247°. `2c6ee72`: figure labels coloured by line, and the palette fitted on the whole page's writing.
- N1/N3 `09ea78b`: boards with two halves read column by column (also below a title row), side labels placed before the line they belong to, margin notes taken only from one vertical stack, crops containing only punctuation dropped. `705f797`: in-page consistency (6_k→b_k when the page already has b_k, θ→Θ beside Ω, a→α when β and γ are in the same formula), array column count widened to the actual cells. `e269eea`: the writing inside figures kept as images is read by the VLM and, after checking against the OCR letters, kept as a caption. `5f36d42`, `a1bb774`: blackboards use a "paper view" (Lab lightness inverted, hue unchanged) for ink, colour and mark detection, and this view is also sent to the VLM and used to generate the figure crops.
- N4 `6e9ae6e`: frames found from straight strokes (with the attached chalk writing, vertical lines and board edges removed), pens of the same colour merged into one frame; ink placed on OCR lines when the number of ink rows does not match the number of transcribed lines. dev arrows are still 3/4.
- N5 `863b962`: vectors starting from the same point share one tail, snapped onto the curve; figure labels see N1. The detector for curve direction marks cannot find the V shapes (they are swallowed by the curve's strokes) and was deleted; flow figures were not done.
- N6 ❌: splitting the text beside a figure out of the text region that encloses it, line by line, into a group of its own so it could be placed side by side made the reading order worse (lecture26 CER 0.014→0.066) and still did not place it side by side, so it was reverted. Indentation levels, c_a≠0 and alignment chains were not completed this round.
- N7 ✅ `3719019`: only one arrow detector kept; the old annotation_arrows.py deleted (output identical on all 23 evaluation photos); all 134 tests pass.
- Rejected attempts (all rejected after being quantified on the evaluation sets): Qwen3-VL-8B as a second verifier with a line-by-line vote (dev CER 0.1109 vs 0.1062, h1–h5 formulas 64 vs 66, no gain on external photos, a LaTeX failure on one frozen photo, and slower); cutting strips by ink projection or OCR lines for the VLM (unreliable cut points, the module was deleted); overlap deduplication (reading order got worse).
- Pause and restart: on 12/7 all foreground and background runs were paused at Sumana's request, and after the restart the web baseline was rerun as a whole set.

**N8 full evaluation (before = 5ad19ef, after = this round's final code; the same OCR/layout cache, 4B verifier)**
| Set (images) | CER | Formulas | Pen-colour accuracy | Coloured-word recall | Coloured-word precision |
|---|---|---|---|---|---|
| dev (5) | 0.1076 → 0.1062 | 73 → 75 /98 | 0.994 → 0.977 | 0.87 → 0.73 | 1.00 → 0.82 |
| h1–h5 (5) | 0.0588 → 0.0557 | 66 → 65 /75 | 0.983 → 0.985 | 0.94 → 0.95 | 0.98 → 0.98 |
| local (2) | 0.0789 → 0.0789 | 9 → 9 /14 | 0.977 → 0.977 | 0.94 → 0.94 | 1.00 → 1.00 |
| external (7) | 0.373 → 0.310 | 56 → 58 /84 | 0.951 → 0.944 | 0.73 → 0.69 | 0.96 → 0.94 |
| frozen (4) | 0.525 → 0.515 | 16 → 17 /25 | 0.380 → 0.984 | 0.00 → 0.97 | 0.00 → 0.97 |
| heldout_all (18) | 0.2664 → 0.2362 | 147 → 149 /198 | 0.910 → 0.970 | 0.67 → 0.90 | 0.97 → 0.98 |
| web (6) | 0.1522 → 0.1522 | 6 → 6 /9 | 0.719 → 0.769 | 0.65 → 0.73 | 0.67 → 0.75 |
| frozen2 (6, scored once) | 0.2924 → 0.3441 | 20 → 19 /21 | 0.456 → 0.562 | 0.15 → 0.41 | 0.16 → 0.34 |

dev fidelity: styles 8/8, layout errors 0/9 and vector figures 4/4 kept; arrows still 3/4. The drop in dev coloured words comes from the slice-rank whiteboard: the dark blue pen and the black pen fall into the same dark pen cluster (measured #404250, close to grey), which is judged blue after white balance, so a few black formulas turn blue and the red writing in the bottom two lines is not detected; it needs a per-stroke classifier, and a threshold rule would also turn h5's blue ballpoint black, so it was not changed.

**Hard acceptance criteria achieved**
- Met: blue ballpoint on lined paper judged blue (h5 87/93, the frozen set's homework page 73/75); pen-colour identity accuracy 0.970 (≥ 0.96); miscolouring 0.55% (≤ 1.5%); dev styles 8/8, layout errors 0.
- Not met: heldout_all CER 0.236 (target ≤ 0.15), formulas 149/198 (≥ 175), coloured-word recall 0.898 (≥ 0.90, just short); external photos CER 0.310 (≤ 0.20); h1–h5 CER 0.056 (≤ 0.04), formulas 65/75 (≥ 70); dev formulas 75/98 (≥ 90); dev arrows 3/4 (≥ 4/4).
- frozen2 (scored only once, no change made after scoring): formulas 19/21 (90%, meeting ≥ 75%); CER 0.344 (not meeting ≤ 0.25, and worse than the baseline 0.292, mainly the coloured-chalk photo f04 going from 0.37 to 0.72, possibly related to blackboard crops being sent to the VLM as the "paper view"); coloured words on the two red-chalk photos: f04 from 0/12 to 12/12, f05 from 0/8 to 7/7 (aligned counts); on two photos the blue pen is still judged black, and on the green-background digital screenshot f07 the black writing is coloured green (miscolouring 0.35).
- The main remaining errors are at the model level: lost superscripts (h4's 7^3 read as 7 3), tensor indices on blackboards, chalk writing, cluttered whiteboards cut into fragments. The stronger locally available model (Qwen3-VL-8B) was not better either as a replacement (Iteration 3) or as a second vote (this round); the next step needs a stronger recognition model or targeted re-reading only on disagreeing tokens, rather than more page rules.
- Time (M1 Pro 16 GB, the 6 web photos, cold start, empty cache): before 1148 s (215 s per page), after 1302 s (241 s per page, +13%); the increase is the VLM reading of the writing inside figures and the re-reading of blackboard crops; the cold-start results score exactly the same as the cached re-render.


---

# Iteration 5 Fifth-round plan: raising recognition accuracy (colour, text, formulas) with stronger models and disagreement-targeted re-reading

> Status: **approved by Sumana on 12/7 (decisions in 5.13), to be implemented by a classmate** (handoff notes in 5.14). Sumana pushes this plan to GitHub. Drawn up on 12/7 at Sumana's request: both routes (switching to stronger recognition models; targeted re-reading where the results disagree) are to be done, with the goal of raising the recognition accuracy of colour, text and formulas, and completing the optimisations left unfinished in Iteration 4.
> Basis: the Iteration 4 final evaluation (`pipeline/evaluation/iter4/results/`, section 4.7, `pipeline/development_history/07-accuracy.md`), and the model survey of 12/7 (section 5.3, with source links in the table; every number not measured locally is marked "to be measured in P0/P1").

## 5.1 Current state and problem analysis (Iteration 4 final numbers)

**Hard targets and current state** (targets carried over from Iteration 4, not lowered):
| Metric | Target | Iteration 4 result | Gap |
|---|---|---|---|
| heldout_all (18 images) CER | ≤ 0.15 | 0.236 | −0.086 |
| heldout_all formula exact match | ≥ 175/198 | 149/198 | 26 |
| heldout_all coloured-word recall | ≥ 0.90 | 0.898 | just short |
| External photos CER | ≤ 0.20 | 0.310 | −0.11 |
| h1–h5 CER | ≤ 0.04 | 0.056 | −0.016 |
| h1–h5 formulas | ≥ 70/75 | 65/75 | 5 |
| dev formulas | ≥ 90/98 | 75/98 | 15 |
| dev arrows | ≥ 4/4 | 3/4 | 1 |
| dev coloured-word recall / precision | No regression (Iteration 3: 0.87 / 1.00) | 0.73 / 0.82 | Regressed |
| frozen2 CER | ≤ 0.25 | 0.344 (baseline 0.292) | Regressed |

**Error type statistics** (the evaluation script's error_types, by number of occurrences):
- heldout_all: subscript missing 379, letter wrong 258, subscript extra 206, letter extra 140, letter missing 117, superscript extra 91, subscript wrong 68, decimal point wrong 59, superscript wrong 39, digit wrong 36. Of these, the frozen set (4 images) contributes letter wrong 203 and subscript missing 160 (chalk photos read wrong as a whole), and the external photos contribute subscript missing 212, subscript extra 199 and decimal point wrong 58 (tensor indices, small writing photographed from afar).
- dev: superscript extra 83, letter missing 45, letter extra 41, superscript missing 41, subscript missing 28, decimal point missing 27.
- web: decimal point missing 25, subscript wrong 19, decimal point extra 15.
- frozen2 (already scored once, aggregate only): letter extra 112, digit missing 83, decimal point extra 66, Greek letter wrong 44.

**Colour confusion** (reference > output):
- dev: red>black 12, black>blue 7 (the slice-rank whiteboard's dark blue pen and black pen in the same cluster).
- heldout_all: purple>black 14, blue>black 9, green>black 6.
- web: green>cyan 12, black>blue 7, blue>black 5.
- frozen2: black>green 42 (the green-background digital screenshot f07), blue>black 23, yellow>green 12.

**Attribution of causes**:
1. Formulas and indices: superscripts, subscripts, decimal points and tensor indices are the largest category. Typical examples: h4's `7^3` read as `7 3` and `7^m` read as `7 m`, corrected by neither the GLM draft nor the 4B verifier. With small writing photographed from afar and thin chalk strokes, the position information of super- and subscripts is lost.
2. Text: chalk photos and cluttered whiteboards. Regions are cut into pieces with scrambled order, and the VLM drops and crosses lines in large regions.
3. Colour: dark blue and black are in the same dark pen cluster, and the identity is judged by white-balancing the whole cluster, with no per-stroke evidence. Coloured backgrounds (digital screenshots) are taken as ink. After "paper view" crops of chalk photos were sent to the VLM, f04's text got worse (0.37→0.72).
4. Models: currently there are only GLM-OCR (0.9B) + Qwen3-VL-4B (4bit). Qwen3-VL-8B was not better either as a replacement (Iteration 3) or as a second vote (Iteration 4). This shows that "a larger model of the same family" is not enough; a different model family is needed, or the models must be applied where there is disagreement.

## 5.2 Overall design of the two routes

- **Route A: stronger recognition models.** Run a "bake-off" of the candidate models with a uniform evaluation protocol (5.4), selecting by role: draft, verifier, third reader (reads only where there is disagreement), formula specialist. Only models that are truly better on held-out data, and within the memory and time budget, are enabled.
- **Route B: disagreement-targeted re-reading.** Collect several candidates for each region (GLM, 4B, the new model, the formula specialist, OCR). Find the tokens or lines on which they disagree, plus symbols that belong to high-risk categories even when they agree (super/subscripts, decimal points, tensor indices, look-alike Greek letters). Re-read these positions in enlarged crops, then choose the final answer by "render comparison + voting + in-page consistency" (5.5).
- The two routes share one candidate cache and selector: a new model can either replace a stage entirely or act only as the judge where there is disagreement.

## 5.3 Candidate model survey (12/7, to be measured locally in P0/P1)

Memory is estimated for 16 GB of unified memory: only one VLM is loaded at any time, and Paddle OCR/layout takes about 1.5 GB. Speeds are rough estimates relative to the current 4B verifier; the P1 measurements are what counts.

| Model | Size / quantisation | Memory (est.) | Speed (est.) | Licence | Good at | Source |
|---|---|---|---|---|---|---|
| GLM-OCR (current draft) | 0.9B | ~2 GB | Baseline | MIT | Layout text, formulas | [GitHub](https://github.com/zai-org/GLM-OCR) |
| Qwen3-VL-4B 4bit (current verifier) | 4B / 4bit | ~2.3–3 GB | Baseline | Apache-2.0 | General, handwriting | [MLX 4bit](https://huggingface.co/Xylolabs/Qwen3-VL-4B-Instruct-MLX-4bit) |
| Qwen3.5-9B (natively multimodal) | 9B / 4bit | ~6.6 GB | About 2× 4B | Apache-2.0 (reported, to be verified) | General vision, mathematical reasoning, handwriting | [Introduction](https://rits.shanghai.nyu.edu/ai/qwen-3-5-small-models-9b-parameters-that-beat-120b/), [review](https://synapsewire.com/en/posts/qwen3-5-small-models-2b-4b-9b-review/) |
| Qwen3.5-4B | 4B / 4bit | ~3.4 GB | ≈ 4B | Apache-2.0 (to be verified) | Can directly replace the current 4B verifier | Same as above |
| PaddleOCR-VL-1.6 | 0.9B / MLX 5–8bit (6bit has quality equal to 8bit; 4bit tends to loop on hard characters) | ~1–2 GB | Fast | Apache-2.0 (to be verified) | Document parsing, formulas (OmniDocBench 96.34, formula CDM 97.53, printed), no handwriting evaluation | [MLX 5bit](https://huggingface.co/mlx-community/PaddleOCR-VL-1.6-5bit), [Apple Silicon tutorial](https://www.paddleocr.ai/v3.7.0/en/version3.x/pipeline_usage/PaddleOCR-VL-Apple-Silicon.html), [paper](https://arxiv.org/pdf/2606.03264) |
| MinerU2.5-Pro-2605 | 1.2B / bf16 | ~3 GB | Fast | To be verified (sources disagree) | Document parsing, formulas (OmniDocBench ~95.7, formulas 97.45) | [HF](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B), [paper](https://arxiv.org/pdf/2604.04771) |
| dots.mocr | 3B / bf16 (can be converted to 4bit) | ~6 GB (4bit ~2 GB) | Medium | MIT | Multilingual documents, olmOCR-Bench 83.9 | [HF](https://huggingface.co/rednote-hilab/dots.mocr) |
| olmOCR 2 | 7B (Qwen2.5-VL fine-tune) / 4bit | ~4.5–5 GB | Slow | Apache-2.0 | Document OCR, formulas; top three in a cursive handwriting evaluation | [Paper](https://arxiv.org/pdf/2510.19817) |
| Chandra OCR 2 | ~5B / MLX 8bit | ~6 GB | Slow | Modified OpenRAIL-M (personal and research use allowed, commercial use restricted) | Handwriting, handwritten formulas, tables (self-reported olmOCR-Bench ~85.8) | [GitHub](https://github.com/datalab-to/chandra), [MLX 8bit](https://huggingface.co/jwindle47/chandra-ocr-2-8bit-mlx) |
| LightOnOCR | 1B | ~2 GB | Fast | To be verified | End-to-end multilingual OCR | [Paper](https://arxiv.org/pdf/2601.14251) |
| Uni-MuMER | Qwen2.5-VL-3B full fine-tune / can be converted to 4bit | ~2–3 GB | Medium | Code and models open source (licence to be verified) | Dedicated to handwritten formulas (CROHME average ExpRate 79.74%) | [Paper](https://arxiv.org/abs/2505.23566) |

References: the handwriting understanding benchmark [WildHandBench](https://arxiv.org/pdf/2608.22959); a formula recognition reward that scores by rendered image, [From Pixel to Precision (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_From_Pixel_to_Precision_Enhancing_Handwritten_Mathematical_Expression_Recognition_with_CVPR_2026_paper.pdf) (the source of the render-comparison idea in 5.5).

**Initial picks** (decided after the P1 measurements):
- General reader: first choice Qwen3.5-9B / Qwen3.5-4B (an upgrade within the same family, good MLX support).
- Document OCR: first choice PaddleOCR-VL-1.6 (small, fast, has MLX, can serve as the third reader).
- Formula specialist: first choice Uni-MuMER (trained specifically on handwritten formulas).
- Chandra OCR 2 may be the strongest on handwriting: it is included in the bake-off; if it wins, it is allowed into the default pipeline (approved on 12/7). Its licence is a modified OpenRAIL-M (personal and research use allowed, commercial use restricted), which must be stated in the README and the model notes.
- Whether olmOCR 2, dots.mocr and MinerU2.5-Pro enter the bake-off depends on MLX availability and the P1 time budget.

## 5.4 Model bake-off protocol (route A)

1. **Do not rerun OCR and layout**: reuse the OCR, layout and region crops of the Iteration 4 final run (`recognition_regions.json` and the crop images). Each candidate model reads the same set of crops once, with the same kinds of prompts (text regions, formula regions, figure labels). Results are cached by (model, crop hash, prompt) in `data/iter5_runs/cands/`.
2. **Scoring**: substitute the candidate results for the regions' verified results, run the same assembly, and score with `evaluate_iter3.py`. The metrics are CER, WER, formula exact match, each error_types category, the colour metrics (to confirm the substitution does not affect colour), plus time per region and peak memory.
3. **Roles tested**:
   - (a) replacing the GLM draft;
   - (b) replacing the 4B verifier;
   - (c) third reader, reading only where there is disagreement;
   - (d) formula specialist, reading only formula regions and formula lines.
4. **Data usage rules**:
   - dev may be analysed page by page and used for tuning.
   - h1–h5, local and web are looked at only in aggregate.
   - The external photos may be analysed for failures page by page (as in Iteration 4).
   - frozen (Iteration 3) and frozen2 (Iteration 4) have both already been scored; in this round they serve only as "aggregate regression sets", not looked at page by page and not used for tuning.
   - frozen3 (5.9) is scored only once, at P7.
5. **Adoption rule**: adopt only if heldout_all CER or formulas improve, no set regresses by more than CER +0.005 or formulas −1, and the time is within the budget (5.12). Every candidate's results are recorded in the execution record at the end of this part, including the rejected ones.

## 5.5 Disagreement-targeted re-reading design (route B)

**1. Candidate sources (per region, per line)**:
- the GLM draft;
- the 4B (or new) verifier;
- the third reader (chosen in P1);
- the formula specialist (formulas only);
- the PaddleOCR line text (text only, for checking at the letter level).

**2. Disagreement detection**:
- Line alignment: cut each candidate into lines by Iteration 4's source_rows / OCR lines. Within a line, first normalise the LaTeX (the same normalisation as the evaluation script), then align at the token level (difflib).
- Text disagreement: two or more candidates differ on a token; or the letter similarity between the VLM line text and the OCR line text is below a threshold (e.g. 0.7).
- Formula disagreement: the candidates' normalised LaTeX differs; or the structure differs (number of super/subscript levels, fractions, brackets, matrix rows and columns).
- High-risk categories (checked even when the candidates agree):
  - two digits separated only by a space (`7 3`, a superscript may have been lost);
  - a single letter followed immediately by a smaller character (possibly a super- or subscript);
  - tensor indices `^{..}{}_{..}`;
  - decimal points (a dot or comma between digits);
  - look-alike Greek letters (α/a, β/B, γ/r, η/n, ν/v).
  Each category is checked on the pixels: the baseline offset and the character-height ratio of the corresponding connected components. A superscript is characterised by a baseline clearly higher than the main character and a character height of about 0.5–0.8 times.

**3. Targeted re-reading**:
- Crop: take the source line box of the line (or formula) where the disagreement is, with a margin of 0.3 line heights on all sides. For a single symbol, take a window of 2 characters to the left and right of it.
- Enlarge: scale uniformly by the measured character height so that the x-height is about 40 px (the idea of Iteration 4's 4.6-A5). The long side is at most 1600 px, to control memory.
- Blackboards and chalk: generate one crop each from the original view and the paper view, both used as candidate inputs (this also settles the choice of the paper view in 5.6).
- How to ask: list the candidates for the strongest model and ask "which of these is this line/formula in the image; if none is right, write the correct one", limiting the output length. For symbol-level questions, ask two-choice or multiple-choice questions (e.g. "is 3 a superscript of 7?").

**4. Choosing the final answer** (in order):
1. **Render comparison**: render each LaTeX candidate to an image (with the existing XeLaTeX batch standalone rendering, or the faster mathtext/KaTeX; decided after timing in P2), binarise it and the original ink, normalise both to the same height, and compute the similarity. The similarity has three parts:
   - the structural edit distance of the column and row projections (following CVPR 2026's Image Matching Score);
   - the matching distance of the connected-component boxes (chamfer distance);
   - the relative positions of super- and subscripts.
2. **Voting**: when two or more of three or more candidates agree, and their render score is not worse than the best candidate's by more than δ, take the majority. Text uses ROVER-style voting after character alignment.
3. **Consistency**: the page's variable table, formulas already seen (Iteration 4's page_consistency), bracket pairing and LaTeX compilability serve as veto conditions.
4. When nothing can decide, keep the verifier's result and record it in `automatic_diagnostics.json`.

**5. Cost limits**:
- At most 20 targeted re-reads per page, each with at most 256 output tokens.
- No re-read when all candidates agree and the item is not in a high-risk category.
- Render comparison at most 1 second per candidate.
- At most 120 seconds of added time per page from re-reading (targeted re-reading is off with `--fast`).
- All results are cached by crop hash and can be reused with `--render-only`.

## 5.6 Colour recognition programme

1. **Per-stroke pen classifier** (for dark blue vs black, purple vs black, coloured chalk):
   - Strokes: connected components of the flat-fielded ink, cut at skeleton junctions.
   - Features: the median of the core pixels in white-balanced Lab (taking the darker core pixels, avoiding anti-aliased edges), chroma, hue, lightness, stroke width, the local paper colour, and Δb*, Δa* relative to the page's darkest pen cluster.
   - Model: logistic regression or a small gradient boosting model, outputting calibrated probabilities. When the confidence is insufficient, judge black (better not to colour than to colour wrongly).
2. **Calibration data**:
   - the coloured words in the dev reference answers, mapped to strokes via the OCR word boxes;
   - synthetic data: writing in different ink colours on clean pages, overlaid with uneven lighting, glare, JPEG compression and blur; with a focus on dark blue/black, dark red/brown, purple/blue, and coloured chalk on blackboards.
   - No held-out or frozen set is used for calibration.
3. **In-page consistency**: first get the probability of each stroke, then fit a mixture model on the a*b* of the page's dark strokes (choosing the number of pens by BIC). Whether dark blue and black can be separated depends on whether the page's dark strokes are bimodal in b*; when unimodal, do not split, to avoid turning black writing blue.
4. **The choice about the paper view**:
   - The paper view continues to be used only for ink, colour and mark detection.
   - The crops sent to the VLM change to "both the original view and the paper view as candidates, decided by the selector of 5.5", no longer using the paper view fixedly (the direct fix of the f04 regression).
   - Acceptance: Iteration 4's blackboard gains are kept (e03, e08), while photos of the f04 kind do not regress. f04 itself can only be seen in aggregate, so the coloured chalk in dev and the external photos is used for verification.
5. **Coloured backgrounds**: for digital screenshots and coloured paper, detect a large uniform background, use the background as the white point, and do not count the background as ink or highlight (the "black>green" of the f07 kind).
6. **Highlight and box colours** stay as in Iteration 4, only re-checked for regressions after the pen classifier goes live.

## 5.7 Text recognition programme (chalk and cluttered whiteboards)

1. **Chalk preprocessing candidates**: the original image, the paper view and a CLAHE-enhanced greyscale image, all three as candidate inputs, decided by the selector and voting of 5.5, without fixing on one of them.
2. **Merging regions on cluttered whiteboards**: small regions fragmented by layout detection are merged into "line blocks" by line alignment and spacing before being sent to the VLM, reducing dropped and crossed lines. The basis for merging is the continuity of OCR lines. This is the opposite direction of the "strip cutting" rejected in Iteration 4: instead of cutting large regions, merge the fragments.
3. **In-page vocabulary correction**: build a vocabulary from the words read by all candidates on the whole page and common course terms, and make constrained corrections only of words that are low-confidence and have similar glyphs.

## 5.8 Unfinished Iteration 4 items

1. **N6 layout**:
   - Side by side (a figure and the text beside it): implement "figure-aware sub-columns" at the `plan_page` level. Within the range of lines the figure occupies, lines of the same region to the right of the figure go into a right sub-column, keeping the reading order of the original region (Iteration 4's failure was splitting them into separate regions, which scrambled the order).
   - The rest: indentation levels, putting c_a≠0 in place, cases/aligned alignment chains, underbraces.
   - Acceptance: the two places [8|9] and [7|6] in dev lecture26 are side by side with the text, with no CER regression.
2. **dev arrows 4/4**: analyse the missing one (snapping of the start and end elements), and after the fix reach arrows 4/4 with no regression in the other arrows.
3. **Boxes and underlines on the external photos** (boxes 0/3, underlines 0/8):
   - Building on Iteration 4's straight-stroke box detection (committed in `6e9ae6e`), add the stroke colour given by the pen classifier and detect "closed quadrilaterals of one colour".
   - Underlines: look for horizontal strokes of the same colour below text lines (allowing for tilt).
4. **Remaining N5**: curve direction marks (now looking for short V shapes on skeleton branches instead of inside the curve band), flow-figure vectorisation (optional, depending on time).
5. **Lost superscripts, tensor indices, chalk, cluttered whiteboards**: handled by 5.5 (high-risk category checks), 5.4 (formula specialist) and 5.7 respectively.

## 5.9 New frozen set frozen3

- Find another 8–10 new photos from openly licensed sources such as Wikimedia Commons, covering:
  - coloured-chalk blackboards;
  - whiteboards mixing dark blue and black;
  - blue, black and red pens on lined paper;
  - formulas with tensors, super- and subscripts, and decimals;
  - digital screenshots (coloured backgrounds);
  - cluttered multi-panel whiteboards.
- Before any processing, select them by the sha256 of the file name, write the reference answers, and record sources and licences.
- Scored only once, at P7. No change is made after scoring, and the result is reported truthfully.

## 5.10 Acceptance criteria

**Final (P7)**, carrying over Iteration 4's hard criteria:
- heldout_all CER ≤ 0.15, formulas ≥ 175/198, coloured-word recall ≥ 0.90;
- external photos CER ≤ 0.20;
- h1–h5 CER ≤ 0.04, formulas ≥ 70/75;
- dev formulas ≥ 90/98, styles 8/8, arrows 4/4, layout errors 0;
- blue ballpoint still judged blue (h5 ≥ 87/93).

New:
- dev coloured-word recall ≥ 0.87, precision ≥ 0.95 (back to the Iteration 3 level);
- heldout_all coloured-word precision ≥ 0.95, miscolouring ≤ 1.5%;
- superscript, subscript and decimal-point errors each reduced by ≥ 50% on heldout_all;
- frozen3: CER ≤ 0.25, formulas ≥ 75%, miscolouring ≤ 5%, reported truthfully.

**Intermediate targets** (if one is not met, analyse the cause first instead of piling on rules):
- After P1 (switching models): heldout_all CER ≤ 0.21, formulas ≥ 158/198.
- After P2 (targeted re-reading): CER ≤ 0.19, formulas ≥ 166/198, h1–h5 formulas ≥ 68/75.
- After P3 (formula programme): formulas ≥ 172/198, dev formulas ≥ 85/98.
- After P4 (colour): dev coloured-word recall ≥ 0.87, heldout_all recall ≥ 0.92.
- After P5 (chalk, whiteboards): external photos CER ≤ 0.24.

## 5.11 Milestones (P0…P7)

After each milestone: all tests pass; the held-out set does not regress (or this is explained in a record like 4.7's); commit locally on main without any attribution. After everything is complete, push once.

| Stage | Content | Deliverables | Acceptance | Expected time |
|---|---|---|---|---|
| P0 | Preparation: verify each candidate's licence and MLX availability and download them (about 25–35 GB, approved); the bake-off script (candidate cache, substitution, scoring); select the frozen3 images and write their reference answers; baseline (= Iteration 4 final) | Candidate model list (with measured memory), baseline in `data/iter5_runs/`, frozen3 reference answers | Baseline numbers identical to Iteration 4 | 0.5–1 day |
| P1 | Model bake-off (route A), the four roles evaluated separately | Each candidate's CER, formulas, error types, time and memory, recorded in the execution record | Models chosen for each role; P1 intermediate targets met, or the reasons explained | 1.5–2 days (mostly compute) |
| P2 | Disagreement detection, targeted re-reading, render-comparison selector (route B) | New modules (candidate alignment, high-risk category detection, render comparison, selector) and unit tests | P2 intermediate targets met; added time per page ≤ 120 s | 2 days |
| P3 | Formula programme: wiring in the formula specialist; checks of super/subscripts, decimal points and tensor indices | Specialist candidates for formula regions, symbol-level re-reading | P3 intermediate targets met | 1.5 days |
| P4 | Colour programme: stroke classifier, synthetic calibration, in-page mixture model, the paper view as a candidate, coloured backgrounds | Classifier, calibration script, synthetic data generator, confusion matrix comparison | P4 intermediate targets met; no regression of h5's blue | 2 days |
| P5 | Chalk and cluttered whiteboards: multi-view candidates, fragment merging, in-page vocabulary | Preprocessing candidates, region merging | P5 intermediate targets met | 1–1.5 days |
| P6 | Unfinished Iteration 4 items: N6 layout, dev arrows 4/4, boxes and underlines on the external photos, direction marks | Layout sub-columns, arrow fix, box and underline detection | dev layout side by side correctly with no regression; arrows 4/4 | 2 days |
| P7 | Full evaluation (frozen3 scored only once), timing, documentation (README, evaluation notes, development_history/08), PLAN execution record, push | Before/after table, acceptance conclusions, report material | Criteria met and not met listed truthfully | 1 day |

About 11–13 days in total, a large share of which is compute time for model evaluation and full runs, which can run in the background.

## 5.12 Risks and the memory and speed budget

- **Memory**: 16 GB of unified memory. Only one VLM is loaded at any time (loaded and unloaded stage by stage, keeping the existing subprocess approach). A 9B 4bit model is about 6.6 GB; together with about 1.5 GB for Paddle and the system's usage it can run, but it cannot stay resident together with other models. 8bit 5–7B models are close to the limit; P0 first measures peak memory, and configurations above 11 GB are not adopted.
- **Speed**: Iteration 4's cold start is about 241 s per page. This round's budget for the default mode is ≤ 480 s per page (≤ 2×); `--fast` turns off targeted re-reading and the third reader and stays ≤ 241 s. The budget was confirmed on 12/7. A model over the budget, even if more accurate, is only an option and does not enter the default pipeline.
- **Licences**: Chandra OCR 2 is a modified OpenRAIL-M, restricting commercial use. As approved on 12/7, it may enter the default pipeline if it wins, but the licence restriction must be stated in the README. The other candidates are MIT or Apache-2.0 (some to be verified). Models with unclear licences do not enter the default pipeline.
- **No fine-tuning**: decided on 12/7: no LoRA or other fine-tuning in this round; only off-the-shelf model weights are used.
- **Overfitting**: all rules and thresholds are tuned only on dev, the external photos and synthetic data; frozen and frozen2 are looked at only in aggregate, and frozen3 is scored only once.
- **Evaluation noise**: each photo has only one reference answer, and the new sets have 6–10 images each. CER changes smaller than 0.005 do not count as improvements.
- **Models "over-correcting"**: large models tend to "correct" handwritten content rather than copy it (a 2026 paper discusses this). The selector goes by image evidence (render comparison), not just the model's text.
- **Disk**: the candidate weights total about 25–35 GB, kept in `pipeline/models/` (not in Git).

## 5.13 Confirmed decisions (12/7, Sumana)

1. **Speed budget**: the default mode may take up to about 2× the time per page (about 8 minutes per photo) in exchange for accuracy. `--fast` keeps Iteration 4's speed.
2. **Chandra OCR 2**: included in the bake-off; if it wins, it is allowed into the default pipeline. Its licence is a modified OpenRAIL-M (personal and research use allowed, commercial use restricted), which must be stated in the README and the model notes.
3. **No fine-tuning**: no LoRA or other fine-tuning in this round; only off-the-shelf model weights are used.
4. **Downloads**: downloading about 25–35 GB of candidate model weights is approved.
5. **frozen3**: 8–10 photos, focusing on:
   - coloured-chalk blackboards;
   - dark blue and black mixed;
   - formulas with tensors, super- and subscripts, and decimals;
   - digital screenshots with coloured backgrounds;
   - cluttered multi-panel whiteboards;
   - blue, black and red pens on lined paper.
6. **The old frozen sets**: in this round frozen and frozen2 serve only as "aggregate-only" regression sets, not analysed page by page and not used for tuning.

## 5.14 Handoff notes for the implementer

**1. Environment** (Apple Silicon, Python 3.12, XeLaTeX required: TeX Live, TinyTeX or MacTeX). Run from the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r web/requirements.txt
.venv/bin/python pipeline/bootstrap.py --backend mlx
pipeline/.venv/bin/python pipeline/doctor.py --vlm-backend mlx
pipeline/.venv/bin/python -m unittest discover -s pipeline/tests
```

- bootstrap downloads the weights of Paddle OCR, the layout model, GLM-OCR and Qwen3-VL-4B into `pipeline/models/` (not in Git).
- New candidate models also go here, with their source and licence recorded in `pipeline/models/SOURCE.json`.
- The unit tests should all pass (134 at the end of Iteration 4).

**2. Where the code and evaluation scripts are**:
- Recognition: `pipeline/recognition/`, including:
  - `vlm_content.py`: region planning, the GLM draft, the Qwen verification, assembly;
  - `vlm_backends.py`, `vlm_server.py`: model loading;
  - `ink_palette.py`, `ink_color.py`, `marks.py`: colours and marks;
  - `page_consistency.py`: in-page consistency rules.
- Layout: `pipeline/reconstruction/document_layout.py`.
- Export: `pipeline/export/`.
- Evaluation: `pipeline/evaluation/iter3/evaluate_iter3.py`. It reads both `iter3/references/` and `iter4/references/` and groups by the `set` field in the reference answers.
- The evaluation images are in `pipeline/evaluation/iter3/images/{dev,heldout,local}`, `iter3/external/images` (including the 4 frozen ones) and `iter4/images/{web,frozen2}`.
- The Iteration 4 before/after scores are in `pipeline/evaluation/iter4/results/`.

**3. Caches**:
- The run caches under `data/` on Sumana's machine (`data/iter4_runs/`, etc.) are not in Git; the implementer needs to regenerate them.
- Each run directory (`--output`) holds the OCR, layout, regions and `document.json`, and the `--formula-work` directory holds the VLM request cache (keyed by the hash of the crop content).
- `--render-only` with the same `--output` and `--formula-work` reassembles without rerunning OCR; only new VLM requests are actually run. The bake-off and the regressions after changes both work this way.

**4. Reproducing the Iteration 4 baseline** (the first step of P0; the code is `d237229`, and the commits after it changed only PLAN.md):

```sh
cd pipeline
for s in dev:evaluation/iter3/images/dev ho:evaluation/iter3/images/heldout local:evaluation/iter3/images/local \
         ext:evaluation/iter3/external/images web:evaluation/iter4/images/web frz2:evaluation/iter4/images/frozen2; do
  name=${s%%:*}; dir=${s#*:}
  .venv/bin/python pipeline.py --input $dir --output ../data/iter5_runs/base/$name --formula-work ../data/iter5_runs/base/${name}_work
done
.venv/bin/python evaluation/iter3/evaluate_iter3.py ../data/iter5_runs/base/{dev,ho,local,ext,web,frz2} --label base --out ../data/iter5_runs/base/eval.json
```

- On an M1 Pro 16 GB, a cold start takes about 4 minutes per image, about 2.5 hours for the 36 images.
- The scores should equal, or be very close to, `pipeline/evaluation/iter4/results/after_*.json`. Iteration 4's dev, held-out and external numbers were obtained by re-rendering on Iteration 3's OCR cache; the web cold-start results were exactly the same as the cached re-render.
- If a fresh run differs from the record, use the fresh run as this round's baseline and say so in the execution record.
- After that, every change is reassembled and scored on these runs with `--render-only`.

**5. Data usage rules**:
- dev may be analysed page by page and used for tuning.
- h1–h5, local and web are looked at only in aggregate.
- The external photos may be analysed for failures page by page.
- frozen and frozen2 are looked at only in aggregate, and not used for tuning.
- frozen3 is no longer looked at once it has been selected and its reference answers written in P0; it is scored only once, at P7, and no change is made after scoring.
- All rules must be general and must not target the content of any single photo.
- Every change must be quantified on the evaluation sets; changes without improvement or with a regression are not merged, and rejected attempts are recorded too.

**6. Commit rules**:
- After each milestone, with all tests passing, commit locally on main; after everything is complete, push once.
- No attribution lines of any kind (e.g. Co-Authored-By) in commit messages and PRs.
- Do not commit `.DS_Store`, and do not use `git commit -a`.
- Do not commit `data/` or model weights.
- After each milestone, write the delivery notes and the before/after numbers in the execution record below.

## 5.15 Execution record

(Appended here milestone by milestone.)
