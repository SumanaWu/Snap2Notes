# 跨平台改造与 XeLaTeX 恢复记录 — v0.5.0

跨平台开发验证：2026-11-21。XeLaTeX 安装与恢复验证：2026-12-05。

## 已完成

- OCR 统一 Paddle / Tesseract / Apple Vision 适配器，保留真实词框；Paddle 默认双视图识别。
- VLM 拆分 MLX 和 Transformers/PyTorch 后端，支持 CPU/CUDA 和可选 CUDA 4-bit；独立环境、模型格式及分片检查。
- Windows/Unix Python 路径兼容、显式 UTF-8、TeX 发行版字体、bootstrap 与 doctor。
- Windows/Linux/macOS CI 配置已加入；没有远程仓库，尚未运行 CI。
- 启动前检查 TeX；自动发现项目本地 TinyTeX 和常见安装路径；保留 xelatex 符号链接名称，避免误以 xetex 格式运行。
- 编译前持久化结构化正文，缺失编译器时仍保留昂贵识别结果；缓存命中明确显示 cached。

## 实测

| 检查 | 结果 |
| --- | --- |
| 本机单元测试 | 73 项通过，含 7 项 TeX 环境/恢复测试 |
| 真实 Paddle OCR | 手写测试图识别到 38 行 / 135 词（首次单视图测试）；双视图入口另行跑通 |
| classic 全流程 | 合成英文图片 → Paddle OCR / FormulaNet → 原生 LaTeX PDF 成功 |
| PyTorch CPU | 随机微型 Qwen3-VL、GLM-OCR 均完成真实图像预处理、加载和生成；不测语义准确率 |
| MLX 全流程 | 白板测试图完成 GLM 初读、Qwen 自动复读及 PDF 编译 |
| 新安装 TeX | TinyTeX-1-darwin v2026.12.04，GitHub 发布摘要校验通过，TeX Live 2026 |
| 当前用户失败运行恢复 | new_handwritten_run 全部区域复用缓存，生成 3 页 PDF、53 个正文条目、0 个图像对象 |
| 编译自动修复 / 人工要求 | 0 / false |
| 编译缺字 / 越界日志 | 0 / 0 |
| PDF 视觉检查 | 3 页全部渲染检查，中文、矩阵及公式正常，无辅助标签 |
| 环境诊断 | doctor --require-vlm 返回 ready: true |

## 当前错误根因

2026-12-05 发现 `/Library/TeX/texbin` 仍指向旧 MacTeX 分发，但 `/usr/local/texlive/2023` 已不存在。当前 PATH 没有可用 xelatex。requests 依赖告警和 ccache 告警没有造成此次中断。

按用户请求，将官方 TinyTeX 安装到项目 `.tools/TinyTeX`，补齐 xecjk、Fandol、TeX Gyre、Libertinus、adjustbox、enumitem 等依赖。没有修改系统旧安装或 shell 配置。下载来源、SHA256 在 `.tools/TEX_SOURCE.json`。使用 render-only 和缓存恢复，不重新运行 OCR/VLM。

## 限制

本机为 Apple M1 / macOS；没有执行 Windows、Linux、CUDA、bitsandbytes 或完整预训练 PyTorch 模型评测。微型随机模型仅证明接口链路能工作，不能证明准确率、速度或真实模型内存需求。换 OCR/推理后端可能改变转写；没有声称全部历史样本的逐符号结果完全一致。

编译成功不代表内容无误。本轮没有训练权重，没有读取 evaluation 中的答案生成正文，没有加入人工操作步骤。旧 v0.4 测试结果保存在 TEST_REPORT_V4.md；原有输出保留。
