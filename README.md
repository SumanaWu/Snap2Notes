# Snap2Notes

Snap2Notes turns local classroom photos into a readable PDF, editable LaTeX, a Word document with editable equations, and Markdown. The web app runs the same recognition pipeline as the command-line tool. Select and order photos, generate notes, compare the PDF with the original images, then download your preferred format. Markdown downloads as `notes.md` or, for notes with figures, a ZIP containing the Markdown and its images.

## Start on Apple Silicon

Use 64-bit Python 3.12 and a working XeLaTeX installation (TeX Live, TinyTeX, or MacTeX). The recognition environment and the web environment are separate.

From the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r web/requirements.txt
.venv/bin/python pipeline/bootstrap.py --backend mlx
pipeline/.venv/bin/python pipeline/doctor.py --vlm-backend mlx
.venv/bin/python -m uvicorn web.app:app --host 127.0.0.1 --port 8001
```

Open [Snap2Notes](http://127.0.0.1:8001/). If the port is already occupied, open the existing app or select a free port. The first setup downloads Paddle OCR and layout weights plus approximately 4.3 GB of quantized GLM-OCR and Qwen3-VL weights. Recognition runs locally after setup. If the doctor reports missing TeX packages, install the packages and fonts it lists. Set `NOTES_TEX_ENGINE` to the absolute XeLaTeX path if discovery fails. The app checks for both vision-language models before enabling Generate notes.

For Windows or Linux, use the `transformers` backend in bootstrap, and use each virtual environment's `Scripts/python.exe` path on Windows. An Apple Silicon run has been demonstrated. Check CPU/GPU memory and run the smoke tests before relying on a different backend in a demo.

## Pipeline

1. Validate and normalize uploaded photos, preserving their selected order.
2. Estimate the board or page boundary and rectify the image when evidence supports it. Paddle OCR provides line and word positions. PP-DocLayoutV3 and a second layout detector propose reading regions.
3. GLM-OCR drafts region content. Qwen3-VL reads the image and draft together; focused crops for small mathematical symbols keep the GLM-OCR reading. Hand-drawn bit-field boxes and coordinate-axes plots are redrawn as vector graphics (TikZ in the PDF, SVG and high-resolution PNG beside them); a drawing that fails the redraw self-check stays as the original crop.
4. Reconstruct headings, indentation, columns, source line breaks and equation alignment from source geometry. A page ink palette keeps pen colours, highlights of any colour, boxes, underlines, separator rules and bold writing; pen-drawn annotation arrows become arrows in the PDF and arrow symbols in Word and Markdown, and short side notes become margin notes. The PDF, Word document and Markdown are all written from one structured note (`content.json`). Inspect the result against the photos, especially small handwritten symbols.

The web app queues one recognition process at a time. Run data and logs are stored under `data/web_runs/`. `result/content.json` stores structured notes, `result/content.tex` contains editable LaTeX, `result/notes.pdf` is the compiled document, `result/notes.docx` the Word document, and `result/notes.md` contains the Markdown. A retry can reuse the job's cached recognition. Earlier saved Markdown notes remain available from Recent runs.

## Project layout

| Location | Purpose |
| --- | --- |
| `web/` | FastAPI routes, local job queue, and English HTML/CSS/JavaScript |
| `pipeline/` | CLI and environment setup, with OCR, recognition, reconstruction, export and runtime modules |
| `pipeline/tests/` and `pipeline/evaluation/` | Software tests and annotated development comparisons |
| `pipeline/examples/` | Recorded kernel-derivation and handwritten-complexity examples |
| `pipeline/development_history/` | Chronological records of the V1–V6 iterations |
| `data/` | Local test photos, uploads and web jobs; excluded from Git |

## Run and test the pipeline directly

From the repository root:

```sh
pipeline/.venv/bin/python pipeline/pipeline.py --input data/4.jpg --output data/validation/whiteboard --ocr paddle
pipeline/.venv/bin/python -m unittest discover -s pipeline/tests -v
.venv/bin/python -m pip install httpx
.venv/bin/python -m unittest discover -s web/tests -v
```

Use `--resume` with the same output directory to reuse matching inference results. `--fast` trades a little accuracy for speed (one OCR pass, unenlarged verifier crops; about a third faster). The larger Qwen3-VL-8B verifier can be downloaded with `pipeline/.venv/bin/python pipeline/download_model.py --model vlm-verifier-8b` and selected with `--vlm-verifier pipeline/models/Qwen3-VL-8B-Instruct-4bit`; it is not the default: on 18 real photos never used for tuning the two verifiers tie (CER 0.266 with 4B, 0.270 with 8B; 147 vs 148 of 198 formulas), and the 8B model is slower (see the [V6 record](pipeline/development_history/06-faithful-notes.md) and PLAN.md section 8). Add `--no-vlm-verifier` for an explicit GLM-only CLI comparison. To recompile saved content without recognition, run `.venv/bin/python -m export.latex_content --output ../data/validation/whiteboard --compile-only` from inside `pipeline/`. See the [pipeline guide](pipeline/README.md) and [evaluation notes](pipeline/evaluation/README.md) for details.

## Evaluation and limitations

`pipeline/evaluation/iter3/` holds the iteration-3 evaluation set: 5 development images, 5 held-out images, 2 unused local photos and 11 openly licensed real photos from Wikimedia Commons (4 of them a frozen set scored once). `evaluate_iter3.py` reports CER, WER, formula match, colour, styles, arrows, redrawn figures and PDF layout checks per set; see the [evaluation README](pipeline/evaluation/iter3/README.md).

Real photos remain much harder than lecture screenshots (CER about 0.06 on the held-out screenshots, 0.37 on the external photos). Known weak spots: chalk on blackboards, cluttered whiteboards split into fragments, blue ballpoint on lined paper read as black, pen colours rendered from photo pixels (whiteboard red can look brownish), and small superscripts, decimal points and Greek letters. The Iteration 4 part of PLAN.md lists the next iteration's work.

The [earlier interactive baseline](https://github.com/SumanaWu/Snap2Notes/tree/5f2f8c1) remains available in Git for reproducing the report's web benchmarks.
