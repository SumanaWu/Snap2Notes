# Photo Notes Pipeline 0.5.0

照片、手写笔记与白板自动转成原生 LaTeX 和纯内容 PDF。公式不回退成图片；原有图示保留。PDF 不添加文件名、区域编号、复核提示或生成的图示说明。默认不需要人工框选、改标点或确认。

## 跨平台后端

| 平台 | OCR / 版面 | 文档识别和自动复读 | 导出 |
| --- | --- | --- | --- |
| Windows x64 / Linux x64 | PaddleOCR / Paddle | PyTorch CPU 或 NVIDIA CUDA | XeLaTeX |
| macOS Apple Silicon | PaddleOCR / Paddle；可选 Apple Vision | MLX / Metal；可选 PyTorch CPU | XeLaTeX |

`--content-engine vlm` 使用 GLM-OCR 初读、Qwen3-VL 自动复读、局部数学读图与字形几何。`classic` 使用 OCR / FormulaNet 组合，资源需求较低。默认 `auto` 在 VLM 就绪时使用它，否则打印原因并使用 classic。两条路径均在本机处理图片，没有 API key 要求，没有训练或微调模型。

## 安装

使用 64 位 Python 3.10–3.13，推荐 3.11。先进入仓库内的 `notes_pipeline` 目录，再执行以下命令，无需激活虚拟环境。

Windows PowerShell：

```powershell
py -3.11 bootstrap.py --profile vlm --backend transformers
.\.venv\Scripts\python.exe doctor.py --require-vlm
.\.venv\Scripts\python.exe pipeline.py --input "D:/Notes/照片" --output runs/my_notes --content-engine vlm --ocr paddle --vlm-backend transformers --vlm-device cpu
```

Linux：

```sh
python3 bootstrap.py --profile vlm --backend transformers
.venv/bin/python doctor.py --require-vlm
.venv/bin/python pipeline.py --input '/path/to/照片' --output runs/my_notes --content-engine vlm --ocr paddle --vlm-backend transformers --vlm-device cpu
```

macOS Apple Silicon：

```sh
python3 bootstrap.py --profile vlm --backend mlx
.venv/bin/python doctor.py --require-vlm
.venv/bin/python pipeline.py --input '/path/to/照片' --output runs/my_notes --content-engine vlm --ocr paddle
```

如只运行 classic，安装用 `--profile classic`、处理用 `--content-engine classic`，诊断去掉 `--require-vlm`。`--skip-download` 只安装环境。主环境在 `.venv`，VLM 环境在 `.venv-vlm`；自动兼容 Windows Scripts/python.exe 和 Unix bin/python。

NVIDIA CUDA：按 [PyTorch 官方选择器](https://pytorch.org/get-started/locally/) 的指引，在 `.venv-vlm` 中安装相应 PyTorch，或给 bootstrap 传 `--torch-index-url <官方wheel-index>`。处理时加 `--vlm-device cuda`。可选安装 `requirements-vlm-cuda.txt` 并加 `--vlm-quantization 4bit`，仅 CUDA 路径支持此 NF4 选项。Paddle 默认仍用 CPU，两个框架的设备配置独立。

Apple Vision 为可选项：macOS 运行 `sh build_native.sh` 后可用 `--ocr vision` 或原来的 `--ocr ensemble`。Windows/Linux 用 `--ocr paddle`，不需要 Objective-C、MLX 或 Apple 框架。

## XeLaTeX 与字体

还需 [TeX Live](https://www.tug.org/texlive/)、[TinyTeX](https://github.com/rstudio/tinytex-releases) 或 [MiKTeX](https://miktex.org/download)。需要 fontspec、xeCJK、amsmath、amsfonts、booktabs、adjustbox、enumitem、TeX Gyre 和 Fandol；Libertinus 可选。默认使用发行版字体，不需要改源码。

2026-12-05 已在当前电脑的 `.tools/TinyTeX` 安装 TeX Live 2026 / XeLaTeX 及所需字体，来源与校验记录在 `.tools/TEX_SOURCE.json`。该本机安装不包含在源码 ZIP 中。程序会从 PATH、项目内安装及常见 TeX 安装目录自动发现编译器；不会修改系统旧 TeX 链接或 shell 配置。

也可显式传 `--tex-engine /full/path/to/xelatex`，或设 `NOTES_TEX_ENGINE`。`--text-font`、`--cjk-font` 接受已安装字体名称或现有字体文件。对应环境变量为 `NOTES_TEXT_FONT`、`NOTES_CJK_FONT`。

程序启动时检查编译器及可检测的 TeX 包/字体，避免识别完成后才发现缺失。独立编译入口即使失败也先保留 `content.json` 和 `content.tex`。

## 模型格式与资源

| 后端 | 初读 | 自动复读 |
| --- | --- | --- |
| MLX | mlx-community/GLM-OCR-4bit | mlx-community/Qwen3-VL-4B-Instruct-4bit |
| PyTorch | zai-org/GLM-OCR | Qwen/Qwen3-VL-4B-Instruct |

MLX 量化权重不能用于 PyTorch。下载器按后端分目录，运行时检查格式、分片完整性，缓存区分后端、设备和模型。转换后的单文件模型附带旧上游分片索引时可正常识别。

MLX 两模型约 4.3 GB；原生 PyTorch 权重约 10 GB 量级，另需环境和缓存空间。CPU 用 FP32，运行 Qwen 的内存占用高于 BF16 权重大小；不能据此认为完整模型适合 8 GB Windows 电脑。`--no-vlm-verifier` 可以只运行初读，减少资源需求，也会失去独立模型复读。首次安装下载公开模型，推理只读本地模型，不上传图片或凭据，不允许自动加载远程模型代码。

模型来源与已有文件 SHA256 见 `models/SOURCE.json`；本轮未下载完整 PyTorch 预训练权重或评测其准确率。

## 使用、恢复与输出

输入为单图或递归目录，支持 JPG/PNG/WebP/TIFF；中文和空格路径加引号。`--limit N` 自然排序取前 N 张，`--resume` 复用匹配的页面推理缓存。

输出：`notes.pdf`、`content.tex`、结构化正文 `content.json` 与引用的图示。候选、坐标、自动校正与诊断保存在独立 JSON，不排进正文。

失败后复用已有版面和 VLM 缓存：

```sh
python3 pipeline.py --output new_handwritten_run --render-only --content-engine vlm --ocr ensemble
```

日志中的 `cached` 表示没有重新运行该模型区域；缺失缓存仍会自动识别。`--ocr ensemble` 是上述 Mac 示例，其他平台用 paddle。只重编已保存的结构化正文：

```sh
python3 latex_content.py --output new_handwritten_run --compile-only
```

将 content.tex 与引用的图示放在同一目录后，也可直接 `xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error content.tex`。

可配置 `--vlm-python`、`--vlm-model`、`--vlm-verifier`、`--formula-work`、`--ocr-det-dir`、`--ocr-rec-dir`。全部文件和子进程显式使用 UTF-8。只有显式 `--pdf-mode diagnostic` 才生成历史检查页。

## 验证

```sh
python3 -m unittest discover -s tests -v
```

73 项单元测试通过。VLM 环境可运行 `python tests/smoke_torch.py`，离线创建微型随机 GLM/Qwen，真实测试图像预处理、模型加载及 CPU 生成；不代表识别准确率。主环境 `python tests/smoke_ocr.py` 测试实际 Paddle 检测和词框，需检测/识别权重。

已在 Apple M1 / macOS 验证 Paddle、classic 全流程、MLX 双模型及 PyTorch CPU 微型模型。Windows/Linux/CUDA 尚未实机验证。仓库根目录的 `.github/workflows/notes-pipeline.yml` 提供三系统单元测试及 Windows/Linux 的 PyTorch/Paddle CPU 集成测试，工作目录为 `notes_pipeline`。本机通过不代表远程 CI 已通过。

细节见 `TEST_REPORT.md`，历史在 TEST_REPORT_V1/V2/V3/V4.md。`evaluation/` 为独立开发评估，推理不读取参考答案。此前所有 sample_run 与 handwritten 输出保留，没有删除或覆盖。

自动完成不等于每个手写字符都正确。反光、潦草笔迹、遮挡、极小符号仍可能误读，不同后端可能产生不同结果；编译通过仅验证语法，不证明数学或转写正确。
