# V1 — Photo recognition prototype

On November 21, 2026, the macOS ARM prototype processed 11 JPG inputs successfully. The organized PDF had 15 pages; the fidelity PDF had 22 pages with original and rectified images. The run produced 97 text regions, 29 math or derivation candidates, three figure candidates and one table candidate. Six suspect background regions were initially excluded but could be restored; 41 items were flagged for review.

Nine unit tests passed. Apple Vision processed all 11 photos, and Tesseract passed a single-image smoke test. The diagnostic inspection page supported page switching, text and box corrections, and reusable correction JSON. Crops and PDF text were checked; embedded Unicode fonts resolved blank glyphs.

Math remained image crops. Weak page boundaries, overlapping content, unreliable handwriting and occlusion remained unresolved. Region counts measure output volume rather than accuracy.
