# Snap2Notes

[中文](README.md) | **English**

Upload photos of blackboards, whiteboards, or handwritten notes to recognize English text, mathematical formulas, and figures locally. Review the Markdown against the original photos, then export it as Markdown, LaTeX, Word, or PDF. Use the language button in the page header to switch between Chinese and English.

## Start on Windows

You need 64-bit Python 3.12. In PowerShell, from the project directory, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install paddlepaddle==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PADDLE_PDX_MODEL_SOURCE = 'bos'
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the [local web page](http://127.0.0.1:8000). On first recognition, official models are downloaded to `data/paddlex`; subsequent runs can use the local cache. Photos, notes, and cropped images are also stored in `data/`. If recognition is interrupted, open the saved note and retry the page.

For GPU use, create a separate virtual environment, install PaddlePaddle 3.3.0 and its runtime for CUDA 12.6 according to the official instructions, then install the project dependencies and set `$env:SNAP_DEVICE = 'gpu:0'`. Set `SNAP_OCR_SIZE` to `small` or `medium` and use `SNAP_FORMULA_MODEL` to select a formula model. To reproduce the RTX 4090 comparison below, use `small` and `PP-FormulaNet_plus-S`, the same weights as on CPU. See [PaddlePaddle Windows installation](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip.md).

## Usage

1. Choose up to 12 photos, select paper, whiteboard, or blackboard for each, and move photos up to reorder them. Check the same-board option for photos of the same board.
2. Select recognition boxes on the original photo to inspect their content. Manually select missed regions. For a photo taken at an angle, mark its four corners and retry. Retrying preserves the saved text; insert the new results using the recognition draft.
3. Edit text, formulas, and order in the editor. Referenced image crops appear below it; missing images are reported on export. Possible revisions remain in the draft for you to review. After confirming the content, view source excerpts linked to their original photos.
4. Export the desired format. Markdown and LaTeX with image crops are delivered as ZIP files. Pandoc writes editable OMML formulas to Word; PDF is converted through Pandoc and laid out locally with Typst.

## Third-party implementations and research

| Purpose | Project and version | Sources |
| --- | --- | --- |
| Perspective correction, enhancement, and same-board alignment | OpenCV, Apache-2.0; four-point homography, CLAHE, ORB, and RANSAC | [Geometric transforms](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html) · [Alignment tutorial](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html) |
| Text and layout | PaddleOCR 3.7.0 / PaddleX 3.7.2, Apache-2.0; PP-OCRv6 and PP-DocLayoutV3 load from official model sources | [OCR API](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.7.0/paddleocr/_pipelines/ocr.py) · [PP-DocLayoutV3 model card](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3) · [RT-DocLayout paper](https://arxiv.org/abs/2606.23344) |
| Formulas | Official PP-FormulaNet_plus-S (CPU) and UniMERNet (GPU configuration); mixed-region handling references Pix2Text | [Formula API and models](https://www.paddleocr.ai/latest/en/version3.x/module_usage/formula_recognition.html) · [UniMERNet paper](https://arxiv.org/abs/2404.15254) · [Pix2Text source](https://github.com/breezedeus/Pix2Text/blob/main/pix2text/text_formula_ocr.py) |
| Formula preview and export | KaTeX 0.16.27 (MIT), Pandoc (GPL-2.0-or-later, separate process), Typst (Apache-2.0) | [KaTeX license](https://github.com/KaTeX/KaTeX/blob/v0.16.27/LICENSE) · [Pandoc manual](https://pandoc.org/MANUAL.html) · [Typst Python package](https://pypi.org/project/typst/) |

See the [Chinese proposal](docs/proposal.md) for evaluation candidates and experimental scope.

## Connect to GitHub

Run `git --version` in PowerShell. If Git is missing, install Git for Windows using the command below and reopen PowerShell. Restart VS Code before reopening its integrated terminal. See the [Git for Windows installation instructions](https://git-scm.com/install/windows).

```powershell
winget install --id Git.Git -e --source winget
```

After checking `git --version` in a new terminal, enter the project directory. If the GitHub repository is empty and the local directory has not been initialized, run the commands below. Use `git status --short` to review files before committing. If Git asks for an identity, set `git config user.name "Your name"` and `git config user.email "your GitHub commit email"` for this repository and retry. See [GitHub's commit email instructions](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address).

```powershell
git init -b main
git add .gitignore app.py recognition.py formula_candidates.py requirements.txt README.md README.en.md docs static test
git status --short
git commit -m "Implement Snap2Notes local workflow"
git remote add origin https://github.com/SumanaWu/Snap2Notes.git
git push -u origin main
```

If the local repository already has commits and an `origin`, check its destination with `git remote -v`, then run `git push -u origin main`. The first HTTPS push may open a browser for Git Credential Manager sign-in. See [GitHub credential instructions](https://docs.github.com/en/get-started/git-basics/caching-your-github-credentials-in-git).

If the remote already has commits, clone it into another directory and copy the source and documentation there before committing and pushing. Add the original course Word file separately if required. `data/` and `.venv/` are excluded.

## Reproduce public sample validation

`test/` contains offline benchmarks, sample validation, and image-processing experiments. Run experiments from the project root, for example `python -m test.experiment_preprocessing`, after supplying the images specified in each script under `data/my_eval/`.


Place the following samples in `data/samples/`, then run `.\.venv\Scripts\python.exe -X utf8 -m test.verify_samples data/samples`. The script runs real models, reports time and block counts per page, and checks all four exports with image crops and Word OMML formulas.

| Save as | Source |
| --- | --- |
| `blackboard.jpg` | David Malone, CC BY 4.0. [Blackboard photo](https://commons.wikimedia.org/wiki/File:Mathematics_(cryptography)_on_a_blackboard.jpg) |
| `whiteboard.jpg` | Skullovitch, CC BY-SA 4.0. [Whiteboard photo](https://commons.wikimedia.org/wiki/File:White_board_with_math.jpg) |
| `paper.jpg` | SucreRouge, CC BY-SA 3.0. [Paper notes](https://commons.wikimedia.org/wiki/File:Mathnote894462.jpg) |
| `formula.png` | PaddleOCR official formula example. [Documentation](https://www.paddleocr.ai/latest/en/version3.x/module_usage/formula_recognition.html) · [Original image](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_formula_rec_001.png) |

The layout model locates and transcribes the official formula sample. It missed `1+1=3-1` on the whiteboard, while PP-OCRv6 small read the entire line correctly and PP-FormulaNet_plus-S read its OCR crop as `I+I=3-I`. The pipeline therefore converts OCR lines to formula blocks when confidence is at least 0.95, the entire line matches numeric equation syntax, and it includes arithmetic; it retains the original coordinates. Complex formulas still use the layout and formula models. Missed regions can be selected manually or reviewed using Pix2Text candidates. [PaddleOCR formula models](https://www.paddleocr.ai/latest/en/version3.x/module_usage/formula_recognition.html) · [Pix2Text mixed recognition](https://github.com/breezedeus/Pix2Text/blob/main/pix2text/text_formula_ocr.py)

After annotation, compare raw OCR and the full pipeline with `test/benchmark.py`. The manifest is a JSON array containing `image` (relative to the manifest), `surface`, and manually transcribed `text`, for example `{"image":"blackboard.jpg","surface":"blackboard","text":"manual transcription"}`. Use the same manifest, image order, environment, and device in separate processes: `python -X utf8 -m test.benchmark manifest.json --pipeline raw` and `python -X utf8 -m test.benchmark manifest.json --pipeline full`.

With the four images above, run `python -X utf8 -m test.benchmark test/sample-benchmark.json --pipeline full --repeats 3` to reproduce the small benchmark. It times the first image, warms up on the others, and then repeats timing. The manifest includes 10 annotated formulas across the blackboard, whiteboard, and standalone formula images. Detection uses one-to-one matches at original-image bounding-box IoU ≥ 0.5; transcription compares LaTeX strings after removing whitespace, so equivalent expressions can count as different. The paper photo is timed but has no formula annotations. CER and WER require manual transcriptions.

Figure annotations use `"figures": [{"box": [left, top, right, bottom]}]` in EXIF-corrected original-image coordinates. The blackboard message arrows are annotated as one flowchart; the whiteboard and formula image were checked and have no figures. An empty array means verified no figures; an omitted field excludes the page from figure scoring. Figure detection uses the same IoU threshold. On an RTX 4090 with small OCR, the full pipeline produced no figure boxes on the three annotated pages, giving recall 0/1.

All full-pipeline runs below use PP-DocLayoutV3 and PP-FormulaNet_plus-S except the UniMERNet comparison. RTX 4090 runs loaded models in separate processes and repeated each of four images three times. Paddle reported cuDNN 9.9 at build time and 9.5 at runtime; sample inference succeeded.

| Pipeline | First image (s) | Warm P50 (s) | Warm P95 (s) | Formula detection matches | Full transcription matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw text OCR, CPU, historical | 10.836 | 2.910 | 6.571 | 0/10 | 0/10 |
| Full, CPU, historical | 15.433 | 4.615 | 9.614 | 1/10 | 0/10 |
| Full, CPU, small, after changes | 11.661 | 4.122 | 7.104 | 2/10 | 1/10 |
| Full, RTX 4090, small, before changes | 6.852 | 0.191 | 0.280 | 1/10 | 0/10 |
| Full, RTX 4090, small, after changes | 7.662 | 0.191 | 0.280 | 2/10 | 1/10 |
| Full, RTX 4090, medium, after changes | 9.140 | 0.214 | 0.337 | 2/10 | 1/10 |
| Full, RTX 4090, small + UniMERNet, after changes | 6.665 | 0.195 | 1.200 | 2/10 | 1/10 |

After the changes, both OCR sizes produced only two formula boxes on the three annotated pages, matching the whiteboard and official formula image. The whiteboard transcription matched; the official sample's LaTeX still differed, and eight blackboard annotations were missed. The whiteboard formula was used to develop the rule, so this is a regression check. Comparing handwriting models still requires an independent holdout split by photo source. [UniMERNet paper and real-world evaluation](https://openaccess.thecvf.com/content/CVPR2026/html/Gu_UniMERNet_A_Universal_Network_for_Real-World_Mathematical_Expression_Recognition_CVPR_2026_paper.html)

Pix2Text returned seven candidates across the same three formula-annotated images, three matching annotations: candidate precision 3/7 and annotation recall 3/10. Blackboard and whiteboard used tiles, with inversion also applied to the blackboard; the formula image used the whole image. Candidates are useful for manual review. These images provide functional validation and preliminary comparison; a full holdout set and further model comparisons remain to be completed.

### Measure formula transcription separately

```powershell
$env:SNAP_FORMULA_MODEL = 'PP-FormulaNet_plus-S'
python -X utf8 -m test.benchmark test/sample-benchmark.json --pipeline formula-crops
$env:SNAP_FORMULA_MODEL = 'UniMERNet'
python -X utf8 -m test.benchmark test/sample-benchmark.json --pipeline formula-crops
```

This mode crops the orientation-corrected original at manually annotated boxes, inverting blackboard crops. It reports the reference, prediction, and full-string match for each crop; timing includes model loading. On RTX 4090, PP-FormulaNet_plus-S achieved 0/10 full-string matches in 8.165 seconds, and UniMERNet 1/10 in 11.918 seconds. UniMERNet read the whiteboard equation correctly; neither model matched the eight blackboard references. The official printed example differed in LaTeX grouping and spacing. UniMERNet weights came from PaddlePaddle revision `795faf5`. [Formula module](https://www.paddleocr.ai/latest/en/version3.x/module_usage/formula_recognition.html) · [Official weights](https://huggingface.co/PaddlePaddle/UniMERNet/tree/795faf56325b38c845bbc31535d661e4c72e5fe0) · [CDM evaluation paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Image_Over_Text_Transforming_Formula_Recognition_Evaluation_with_Character_Detection_CVPR_2025_paper.pdf)

## Pix2Text formula detection comparison

A separate Windows CPU environment used Pix2Text 1.1.4, CnSTD 1.2.8, RapidOCR 3.9.2, ONNX Runtime 1.19.2, and MFD 1.5 weights. Direct detection on the four samples produced no candidates on the three photographs and one on the official formula image. After blackboard inversion and four 65%-overlapping tiles per photograph, it produced five blackboard candidates and one each for whiteboard and paper. Manual review found formulas, English text, and large mixed regions among the blackboard candidates; the whiteboard candidate included digits and a figure. The sample is too small to calculate recall and false-positive rates from this comparison. The main pipeline continues to use its configured layout model and manual selection. [MFD 1.5 model card](https://huggingface.co/breezedeus/pix2text-mfd-1.5) · [Detector source](https://github.com/breezedeus/Pix2Text/blob/main/pix2text/formula_detector.py)

Install those versions in a separate environment and download `pix2text-mfd-1.5.onnx` from the model card, then run the following. Coordinates refer to the EXIF-corrected original. Overlapping tiles can yield duplicates; all tile detections are retained for review.

```powershell
python -X utf8 formula_candidates.py MODEL_PATH PHOTO_PATH --surface blackboard --tiles --output candidates.json
```

Set `$env:SNAP_LAYOUT_TILES='1'` to try overlapping layout tiles for large boards. CPU tests on the existing blackboard and whiteboard samples took approximately 26.6 and 14.7 seconds, respectively, without finding additional formulas or figures. This option is disabled by default and needs validation on more annotated photos.

### Find formula candidates in the web page

Formula candidates use a separate Pix2Text environment. The following creates it in the project and downloads the official MIT-licensed weights. System Python 3.12 is required; the first installation downloads PyTorch and other dependencies.

```powershell
python -m venv data/mfd-env
.\data\mfd-env\Scripts\python.exe -m pip install pix2text==1.1.4 cnstd==1.2.8 rapidocr==3.9.2 onnxruntime==1.19.2
New-Item -ItemType Directory -Force data/mfd
Invoke-WebRequest 'https://huggingface.co/breezedeus/pix2text-mfd-1.5/resolve/main/pix2text-mfd-1.5.onnx' -OutFile data/mfd/pix2text-mfd-1.5.onnx
```

Restart the web server, open a photo, and select “Find formula candidates.” Orange boxes mark regions to review. Select one and then “Recognize selected candidate” to insert the result at the editor cursor. Detection can select text or figures, so check against the original. Set `SNAP_MFD_PYTHON` and `SNAP_MFD_MODEL` to use other environment and model paths.

## Automatic recognition and LaTeX export pipeline

[notes_pipeline](notes_pipeline/README.md) provides a standalone command-line workflow with Paddle OCR, MLX / PyTorch document recognition, automatic verification, and native LaTeX / PDF export. Enter `notes_pipeline` and follow its setup instructions; it uses separate dependencies and model caches.
