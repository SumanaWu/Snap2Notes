# V7 — Accuracy on real photos: pen identity, blackboards, reading order

Iteration 4 (December 2026, on `main`) set out to raise recognition accuracy on real classroom photos: pen colours, text, formulas, and figures. The plan, the acceptance criteria (raised on 12/7 at the owner's request) and the per-milestone notes, all in Chinese, are in `PLAN.md`, part 4. Every number below comes from `pipeline/evaluation/iter3/evaluate_iter3.py`. The raw results are in `pipeline/evaluation/iter4/results/`.

## Evaluation set

Iteration 4 kept the iteration-3 sets and added two groups of openly licensed Wikimedia Commons photos. Sources and licences are in `pipeline/evaluation/iter4/SOURCES.md`.

| Set | Images | Use |
| --- | --- | --- |
| dev | 5 | Tuning |
| held-out h1–h5 | 5 | Aggregate checks only |
| local | 2 | Aggregate checks only |
| external | 7 | Failure analysis on outputs (never the frozen ones) |
| frozen (iteration 3) | 4 | Aggregate numbers only |
| web (new) | 6 | Scored at the end |
| frozen2 (new) | 6 | Chosen by hash before any output existed; scored once at the end |

`heldout_all` is the 18 non-dev photos of iteration 3: held-out, local, external and frozen. Two downloads were dropped before any processing because no reliable reference could be written (a blurred close-up, and Kurrent cursive). They are listed in SOURCES.md.

New metrics:
- pen-colour confusion (reference > output);
- miscolouring rate (black reference words that came out coloured);
- an error-type count (superscript, subscript, Greek, decimal point, digit, letter, symbol, each as wrong, missing or extra).

The dev reference of the slice-rank board was corrected in N2: its last two lines are red on the board. As a result, dev coloured recall in the tables below is measured against 30 coloured words instead of 20.

## What changed

| Milestone | Change | Commit |
| --- | --- | --- |
| N0 | Evaluation photos and references, colour and error-type metrics. Removed the diagnostic PDF mode, the alternative OCR engines, manual correction files and old evaluation scripts | `6eae007` |
| N2 | Pens identified after white balance and rendered in a clear standard colour of their identity (`--color-mode source` keeps photo colours); highlighters mapped to standard marker colours | `85a6cbb` |
| N1/N3 | Two-half boards read column by column (also below a title row); side labels before their line; margin notes only from one stack; stray punctuation crops dropped | `09ea78b` |
| N1 | Page-consistency rules (`b_k` for `6_k` when the page has `b_k`, Θ beside Ω, α among β and γ); array column spec widened to the cells written | `705f797` |
| N1/N5 | Words inside kept raster figures read by the VLM, checked against OCR letters, kept as a caption line | `e269eea` |
| N2/N4 | Blackboards analysed as paper (Lab lightness inverted, hue kept) for ink, colour and marks | `5f36d42` |
| N4 | Frames also found from straight strokes; pens of the same rendered colour draw one frame; ink placed on OCR rows when ink rows do not match the line count | `6e9ae6e` |
| N2 | Blue/purple boundary at 247° (violet duplicator ink is purple, navy ballpoint stays blue) | `ce4fdb0` |
| N2/N5 | Figure captions coloured per label; palette fitted on all page writing | `2c6ee72` |
| N1/N3 | Blackboard crops sent to the VLM (and shown in figures) as dark writing on a light page | `a1bb774` |
| N5 | Vectors drawn from one point share one tail, placed on the curve | `863b962` |
| N7 | One arrow detector: the old leading-arrow recovery removed (it changed no output on any photo) | `3719019` |

**Tried and not kept.** Each of these was measured on the evaluation sets and rejected:
- **Qwen3-VL-8B as a second verifier with a line vote.** It made results worse: dev CER 0.1109 vs 0.1062, h1–h5 formulas 64 vs 66 of 75, no gain on the external photos, and a LaTeX failure on one frozen photo. It also took longer.
- **Line strips for the VLM.** Large regions were cut into rows from ink profiles or OCR rows. The cuts were unreliable on whiteboards, so the module was deleted.
- **Direction marks on curves.** The detector found none, because the chevrons merge into the curve's stroke band.
- **A duplicate-overlap filter.** It made reading order worse.
- **Text beside a figure as its own layout group.** The text was split out of the enclosing region by line positions. Reading order got worse (lecture 26 CER 0.014 → 0.066), and the text still did not end up next to the figure.

## Before and after (report section 5.4)

The before column is the iteration-3 final code (`5ad19ef`). The after column is the iteration-4 final code. Both were rendered from the same OCR and layout caches with the 4B verifier; new VLM requests were run where the crops changed.

| Set (images) | CER | WER | Formulas | Pen-colour accuracy | Coloured recall | Coloured precision |
| --- | --- | --- | --- | --- | --- | --- |
| dev (5) | 0.1076 → 0.1062 | 0.0994 → 0.0994 | 73 → 75 /98 | 0.994 → 0.977 | 0.87 → 0.73 | 1.00 → 0.82 |
| h1–h5 (5) | 0.0588 → 0.0557 | 0.118 → 0.118 | 66 → 65 /75 | 0.983 → 0.985 | 0.94 → 0.95 | 0.98 → 0.98 |
| local (2) | 0.0789 → 0.0789 | 0.299 → 0.299 | 9 → 9 /14 | 0.977 → 0.977 | 0.94 → 0.94 | 1.00 → 1.00 |
| external (7) | 0.373 → 0.310 | 0.522 → 0.463 | 56 → 58 /84 | 0.951 → 0.944 | 0.73 → 0.69 | 0.96 → 0.94 |
| frozen (4) | 0.525 → 0.515 | 0.596 → 0.558 | 16 → 17 /25 | 0.380 → 0.984 | 0.00 → 0.97 | 0.00 → 0.97 |
| heldout_all (18) | 0.2664 → 0.2362 | 0.399 → 0.367 | 147 → 149 /198 | 0.910 → 0.970 | 0.67 → 0.90 | 0.97 → 0.98 |
| web (6) | 0.1522 → 0.1522 | 0.411 → 0.411 | 6 → 6 /9 | 0.719 → 0.769 | 0.65 → 0.73 | 0.67 → 0.75 |
| frozen2 (6, scored once) | 0.2924 → 0.3441 | 0.490 → 0.531 | 20 → 19 /21 | 0.456 → 0.562 | 0.15 → 0.41 | 0.16 → 0.34 |

Notes:
- **Frozen photos, colour.** The largest colour gain is the blue ballpoint on lined paper. It came out black before and now comes out blue: 73 of 75 coloured words on the frozen homework page, and 87 of 93 on h5.
- **Dev colour drop.** The slice-rank whiteboard's dark navy marker and its black marker fall into one dark pen cluster (measured colour #404250, almost grey). White balance makes that cluster blue, so a few black formulas come out blue, and the two red bottom lines are not found. Separating these needs a per-stroke classifier. A threshold rule would also turn the h5 blue ballpoint black.
- **frozen2, scored once.** Text got worse overall (CER 0.29 → 0.34). Most of the loss is one coloured-chalk photo (f04), where CER went from 0.37 to 0.72. Its red chalk is now found (12/12 coloured words), but its text reads worse; the likely cause is that dark-board crops are now sent to the VLM as a light page. On the two red-chalk photos, coloured words went from 0/12 to 12/12 (f04) and from 0/8 to 7/7 aligned (f05). Two problems remain:
  - Blue ink on two photos is still read as black.
  - A digital screenshot with a green background (f07) has its black writing coloured green. This is why the frozen2 miscolouring is high (0.35).

  No change was made after seeing these numbers.
- **Styles and figures.** Style recall on dev stayed at 8/8, arrows at 3/4, redrawn figures at 4/4 and PDF layout errors at 0/9. The external photos' boxes (0/3) and underlines (0/8) are still not found.

**Speed.** Cold end-to-end runs on the 6 web photos (M1 Pro, 16 GB, empty caches, 4B verifier). The final cold run produced exactly the scores of the cached run above.

| Code | Total | Per photo (log) | Per page (evaluator) |
| --- | --- | --- | --- |
| Before (`5ad19ef`) | 1148 s | 55–508 s | 215 s |
| After | 1302 s (+13 %) | 62–520 s | 241 s |

The extra time is the VLM reading of words inside kept figures and the re-read of blackboard crops as a light page. Accuracy was given priority over speed, as agreed.

## Acceptance criteria (12/7)

| Criterion | Target | Result | Met |
| --- | --- | --- | --- |
| heldout_all CER | ≤ 0.15 | 0.236 | no |
| heldout_all formulas | ≥ 175/198 | 149/198 | no |
| heldout_all coloured recall | ≥ 0.90 | 0.898 | no (just below) |
| external CER | ≤ 0.20 | 0.310 | no |
| h1–h5 CER | ≤ 0.04 | 0.056 | no |
| h1–h5 formulas | ≥ 70/75 | 65/75 | no |
| dev formulas | ≥ 90/98 | 75/98 | no |
| dev fidelity (styles 8/8, arrows ≥ 4/4, layout errors 0) | no regression | 8/8, 3/4, 0/9 | styles and layout yes; arrows still 3/4 |
| blue ballpoint on lined paper read as blue | yes | 87/93 (h5), 73/75 (frozen homework) | yes |
| pen-identity accuracy ≥ 0.96, miscolouring ≤ 1.5 % | | 0.970, 0.55 % | yes |
| frozen2 CER ≤ 0.25, formulas ≥ 75 % | report | CER 0.344, formulas 19/21 (90 %) | formulas yes, CER no |

Most accuracy targets were not reached. The remaining errors are model-level:
- **Dropped superscripts.** For example, `7^3` read as `7 3` in h4.
- **Tensor indices.** `J^{-1\alpha}{}_\mu` on a chalk board is misread.
- **Chalk.** Text on chalk boards is hard to read.
- **Whiteboard clutter.** Cluttered whiteboards are split into fragments.

These errors need a stronger reading model or targeted re-reads of disputed tokens, not page rules. Iteration 4 tested the one stronger local verifier available, Qwen3-VL-8B, both as a replacement in iteration 3 and as a second vote here. Neither was better.

## Limits

- **Layout.** Text written beside a figure inside the same detected region is printed below the figure. Indentation levels, `cases`/`aligned` chains and underbraces were not reworked.
- **Colour.** Dark marker on whiteboards is confused with black. Coloured chalk is found, but its words often are not matched to the reference, because the chalk OCR is poor.
- **Frames and underlines.** On the external photos they are still not found. On boards, the drawn lines touch the writing.
- **Sample size.** The evaluation sets are small: one reference per photo, and only 6 photos in each new set.
