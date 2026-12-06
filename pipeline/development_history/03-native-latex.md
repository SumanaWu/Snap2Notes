# V3 — Native LaTeX export

On November 21, 2026, the pipeline reused preprocessing and OCR from V2 for the same 11 images. OCR word boxes and row geometry helped split formula crops. PP-FormulaNet candidates and glyph-level rules produced native inline and display math, and the renderer emitted native tables while preserving genuine diagrams as images.

The pipeline produced an 11-page PDF with 88 math transcription records and two original figures. It passed 26 tests and required no manual correction or compilation repair in the recorded run. The compiled result and separately compiled source bundle produced the same extracted content. All pages were visually checked for clipping and missing characters.

The 88 records count emitted pieces, not correct formulas. Some variable and glyph errors remained. No manual labels were read at inference, and no weights were fine-tuned.
