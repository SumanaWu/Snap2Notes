# V4 — VLM re-reading and handwriting regressions

On November 21, 2026, four additional whiteboard and handwritten photos exposed column-order mistakes, missed low-score lines, small indices and superscripts, and diagram contamination. This stage separated columns and figures, added GLM-OCR and Qwen3-VL re-reading, and used focused crops and glyph geometry for selected symbols. LaTeX cleanup was corrected for arrows, delimiters and matrices.

All four inputs produced output, totaling four PDF pages, 55 math records, and four genuine diagram images. There were zero math bitmap fallbacks, compilation repairs, or manual corrections. Forty-six unit tests and 15 targeted regression checks passed. Examples included strict inequalities, star indices, multi-column arrow text, an isolated superscript, matrix delimiters and a closed integral sign.

These are development checks for exposed failures. They do not measure generalization or compare VLM accuracy against V3 on the same held-out photos. The Apple M1 test used quantized MLX weights totaling about 4.3 GB.
