# V2 — Layout and OCR regression improvement

The same 11 photos were compared on November 21, 2026, on macOS ARM. PP-DocLayoutV3 replaced PP-DocLayout_plus-L as the primary layout model. Apple Vision read the enhanced and color views, and a Paddle line recognizer supplied additional candidates. Document-specific connective and variable evidence improved selected text, with raw alternatives retained. Column ordering and figure/table grouping were also improved.

| Measure | V1 | V2 |
| --- | ---: | ---: |
| Regions with at least 90% ink coverage | 11/14 | 14/14 |
| Mean ink coverage | 82.54% | 99.04% |
| Annotated background false captures | 1/10 | 0/10 |
| Normalized edit errors across 331 reference characters | 5 | 0 |
| Exact normalized text strips | 12/15 | 15/15 |

The fixed development annotations informed the improvements. Coverage measures ink in same-type crops, and text normalization removes case and selected punctuation. These metrics do not measure full-document or held-out performance. All 11 inputs succeeded, with 14 organized pages and 22 fidelity pages. Eighteen unit tests passed, original image hashes were retained, and the diagnostic correction flow was verified. Formula crops remained images.
