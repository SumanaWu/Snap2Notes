# Recognition pipeline

The CLI and web app share the same recognition and export code. Start with the [root README](../README.md) for setup and the browser workflow.

## CLI on macOS or Linux

From this directory:

```sh
python3.12 bootstrap.py --backend auto
.venv/bin/python doctor.py
.venv/bin/python pipeline.py --input ../data/4.jpg --output ../data/validation/whiteboard --ocr paddle
```

On Windows use the Transformers backend and `.venv/Scripts/python.exe`. Apple Silicon uses MLX by default. Use `--vlm-backend transformers --vlm-device cpu` to select the PyTorch CPU path, or `--vlm-device cuda` with an appropriate NVIDIA PyTorch installation. MLX and PyTorch weights are distinct. See `models/SOURCE.json` for weight provenance. Paddle model/device settings are independent of the VLM device.

The input may be an image or a recursively scanned folder. Number filenames to specify order. The default content mode produces `content.json`, `content.tex`, `notes.pdf`, `notes.docx`, `notes.md` and a `figures/` folder (original crops, and SVG/PNG for redrawn figures). Keep the `figures/` folder alongside `notes.md` when moving notes with images.

To reuse compatible cached recognition, add `--resume` to the same command. To regenerate with saved document geometry use `--render-only`. To compile saved structured content without recognition run `.venv/bin/python -m export.latex_content --output <run-directory> --compile-only`. XeLaTeX can be set with `NOTES_TEX_ENGINE` or `--tex-engine`. The TeX preflight checks for the required packages and fonts.

A crop for which a model returns nothing is left empty instead of stopping the run, and a large layout "image" box that contains many text lines (a whole board photographed from afar) is read as text.

Speed and accuracy options: `--fast` (= `--ocr-passes 1 --verify-scale 1`), `--verify-policy all|regions|selective|none` (default `regions`: the verifier re-reads regions, not focus crops), `--vlm-verifier models/Qwen3-VL-8B-Instruct-4bit` after `download_model.py --model vlm-verifier-8b`, and `--second-verifier <model>` for a line vote between two verifiers (experimental, not better on the evaluation set). Colour: `--color-mode standard` (default) renders each pen in a clear standard colour of its identity; `--color-mode source` keeps the colour measured from the photo. `--column-mode side-by-side` keeps a board's columns next to each other instead of stacking them. The web app can keep the models loaded between jobs with `SNAP2NOTES_RESIDENT_VLM=1`; on a 16 GB Mac this gave no gain.

The automatic workflow uses [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) for geometry, [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) for drafting, and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) for re-reading. Pass `--no-vlm-verifier` for an explicit GLM-only experiment. Compare any generated transcription against the original for formulas, ambiguous symbols, and occluded content.

## Development records

[V1 prototype](development_history/01-prototype.md), [V2 annotated comparisons](development_history/02-layout-and-ocr.md), [V3 native LaTeX](development_history/03-native-latex.md), [V4 VLM regressions](development_history/04-vlm-handwriting.md), [V5 portability and recovery](development_history/05-portability-and-recovery.md), [V6 faithful notes](development_history/06-faithful-notes.md) and [V7 accuracy](development_history/07-accuracy.md). The [evaluation guide](evaluation/README.md) describes the fixed development checks; the [iteration-3 evaluation set](evaluation/iter3/README.md) has the dev, held-out and real-photo (local, external, frozen) references and metrics, and the [iteration-4 additions](evaluation/iter4/README.md) the web and second frozen photos. Score a run with `.venv/bin/python evaluation/iter3/evaluate_iter3.py <run-dir> --label <name>`.
