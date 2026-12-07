# V6 — Faithful notes: layout, styles, Word export, arrows and redrawn figures

Iteration 3 (December 2026, branch `iteration-3`) aimed to reproduce what was on the page, not just its text and formulas. It kept the pipeline fully local and automatic. The plan, decisions and per-milestone notes (in Chinese) are in the repository's `PLAN.md`. Every number below comes from `pipeline/evaluation/iter3/evaluate_iter3.py`, and the raw results are in `pipeline/evaluation/iter3/results/`.

## Evaluation set

The evaluation set was added in M0.

| Set | Images | Contents | Use |
| --- | --- | --- | --- |
| dev | 5 | Lecture 26, Circulation, Slice Rank whiteboard, complexity proof, kernel homework | Tuning |
| held-out | 5 | Two blackboards and three coloured note pages | Regression checks only |

Hand-written reference answers record:
- line text and formulas;
- ink colour per line or run;
- highlights, boxes, underlines and separator rules;
- arrows and figure types;
- layout checks measured on the compiled PDF.

The held-out photos went through the web app once during iteration 2. They are therefore not a fully independent test. New, never-processed photos would be a better test set for the report.

## What changed

| Milestone | Change | Commit |
| --- | --- | --- |
| M0 | Per-stage timings, evaluation set, metrics script | `f9c73fb` |
| M1 | No joins across columns, source line breaks kept, stacked page columns, separator rules | `c54a38c` |
| M2 | Note IR v3 (styles, annotations, diagrams, legacy upgrade); Word export with editable OMML equations | `31ed7cf` |
| M3 | Page ink palette, highlights of any colour, positional colouring, boxes, underlines, verified bold | `9e591ee` |
| M6 | Verifier skips focus crops, `--fast` preset, token budgets, optional resident VLM server, double-subscript repair | `2ea34e6` |
| M7 | Line-preserving verifier prompt; Qwen3-VL-8B download and evaluation; optional second-verifier vote | `89dd9b7` |
| M4 | Annotation arrows from pen strokes (TikZ overlays in the PDF, glyphs in Word and Markdown), margin notes | `4ea2712` |
| M5 | Bit-field boxes and axes plots redrawn as TikZ/SVG/PNG, with a self-check and fallback to the crop | `a4180f0` |

## Before and after (report section 5.3)

**Quality.** The before column is the M0 baseline; the after column is the final iteration-3 default (M5).

| Metric | dev before | dev after | held-out before | held-out after |
| --- | --- | --- | --- | --- |
| Character error rate | 0.111 | 0.108 | 0.059 | 0.059 |
| Word error rate | 0.099 | 0.099 | 0.118 | 0.118 |
| Formulas exactly matched | 66/98 | 73/98 | 66/75 | 66/75 |
| Ink colour accuracy (aligned words) | 0.974 | 0.994 | 0.985 | 0.983 |
| Coloured-word recall | 0.41 | 0.87 | 0.95 | 0.94 |
| Highlights, boxes, underlines, rules | 0/8 | 8/8 | 2/3 | 2/3 |
| Annotation arrows | 0/4 | 3/4 | 5/6 | 5/6 |
| Figures redrawn as vectors | 0/4 | 4/4 | – | – |
| Layout errors in the PDF | 8/9 | 0/9 | 0/0 | 0/0 |

**Speed.** Wall-clock time for the same three photos used by the plan, measured on an M1 Pro with 16 GB of memory. Each run was a cold start with an empty transcription cache.

| Configuration | Total | OCR stage | GLM-OCR | Qwen3-VL |
| --- | --- | --- | --- | --- |
| Before (M0) | 216.8 s | 71.6 s | 41.2 s | 95.6 s |
| After, default | 189.3 s (−13%) | 68.3 s | 41.2 s | 69.0 s |
| After, `--fast` | 138.0 s (−36%) | 38.4 s | 40.9 s | 47.6 s |

**Larger verifier.** Qwen3-VL-8B (4-bit) was compared with the 4B verifier, using the same OCR and draft caches.

| Set | 4B CER / WER / formulas | 8B CER / WER / formulas | 8B verifier time |
| --- | --- | --- | --- |
| dev | 0.106 / 0.099 / 73 | 0.095 / 0.031 / 73 | ×1.8 |
| held-out | 0.059 / 0.118 / 66 | 0.069 / 0.143 / 65 | ×1.7 |

The 8B model is better on the dense dev homework but worse on held-out. It remains an option (`--vlm-verifier`), not the default.

## Limits

- **Speed:** the speed target (≤ 90 s cold, ≤ 45 s with resident models) was not reached. On 16 GB, keeping both models loaded gave no gain.
- **Transcription errors:** some known errors remain: `O(2.7551^n)`, `x^\alpha y^\beta z^\gamma` on the whiteboard, and `2^8`.
- **Figure redrawing:**
  - It was tuned on the four dev figures only. The held-out set has no figures, so it was never tested independently. Synthetic tests and the self-check fallback limit the risk.
  - Box text comes from OCR.
  - Axis labels are kept as small ink images.
  - General shapes, Word tables for bit fields, and the direction marks on curves are future work.
- **Arrows:** detection was tuned on dev. The whiteboard was the riskiest scene: its border, magnets and an underbrace were all detected as arrows during tuning, until rules were added to exclude them.
- **Word output:** equations in `notes.docx` were checked with pandoc, not opened in Microsoft Word.
