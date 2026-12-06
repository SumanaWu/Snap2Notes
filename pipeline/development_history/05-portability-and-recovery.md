# V5 — Portability and XeLaTeX recovery

The platform work separated OCR adapters, MLX and PyTorch runtimes, and model formats. The Apple Silicon tests verified real Paddle OCR, the historical classic pipeline on a synthetic input, and full local MLX inference. Tiny random GLM/Qwen models exercised the PyTorch CPU interface. Full pretrained PyTorch, Windows/Linux hardware, and CUDA were not verified. The 73-test local suite included environment, layout, and recovery cases.

On December 5, 2026, a stale machine-wide TeX link prevented compilation in a recorded development run. Project-local TinyTeX and preflight checks fixed discovery without modifying the system link. Cache reuse produced three pages from 53 structured entries with zero raster images, repairs, missing glyphs, or overflow warnings. Each page was visually checked. Content is persisted before compilation, allowing a later TeX retry.

The latest source-aware build uses VLM transcription and keeps OCR evidence for layout. The recorded runs show working output and recovery. They cannot establish transcription accuracy on unseen notes.
