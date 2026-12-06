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

The input may be an image or a recursively scanned folder. Number filenames to specify order. The default content mode produces `content.json`, `content.tex`, `notes.pdf`, `notes.md` and original figure crops. Keep the `figures/` folder alongside `notes.md` when moving notes with images. The diagnostic CLI mode retains raw OCR, overlays, and the optional correction workflow. CLI diagnostic tools are separate from the web app.

To reuse compatible cached recognition, add `--resume` to the same command. To regenerate with saved document geometry use `--render-only`. To compile saved structured content without recognition run `.venv/bin/python -m export.latex_content --output <run-directory> --compile-only`. XeLaTeX can be set with `NOTES_TEX_ENGINE` or `--tex-engine`. The TeX preflight checks for the required packages and fonts.

The automatic workflow uses [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) for geometry, [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) for drafting, and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) for re-reading. Pass `--no-vlm-verifier` for an explicit GLM-only experiment. Compare any generated transcription against the original for formulas, ambiguous symbols, and occluded content.

## Development records

[V1 prototype](development_history/01-prototype.md), [V2 annotated comparisons](development_history/02-layout-and-ocr.md), [V3 native LaTeX](development_history/03-native-latex.md), [V4 VLM regressions](development_history/04-vlm-handwriting.md), and [V5 portability and recovery](development_history/05-portability-and-recovery.md). The [evaluation guide](evaluation/README.md) describes the fixed development checks.
