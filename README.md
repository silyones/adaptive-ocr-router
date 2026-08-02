# Adaptive OCR Router

An adaptive multi-OCR routing system that selects the best OCR engine per document based on image features, rather than running every engine on every page.

## Overview

Different OCR engines excel on different inputs — printed text vs handwriting, clean scans vs noisy photos, Latin vs mixed scripts. This project trains a lightweight router (scikit-learn / XGBoost) on image-level features to predict which engine will perform best, then fuses outputs via confidence scoring and voting when needed.

**Supported engines:** Tesseract, PaddleOCR, EasyOCR, TrOCR (via Hugging Face Transformers).

## Project layout

```
datasets/          IAM and custom evaluation datasets
features/          Image feature extraction for routing
models/            Per-engine OCR wrappers
router/            Dataset building, training, evaluation, inference
fusion/            Confidence scoring and voting strategies
evaluation/        CER / WER metrics
app/               FastAPI service
frontend/          UI (placeholder)
results/           Evaluation CSV outputs (gitignored)
```

## Hardware notes

Target GPU: RTX 4050 (6 GB VRAM). PyTorch uses **CUDA 12.6** wheels stored under `.wheels/` (gitignored). You do **not** need the CUDA Toolkit on PATH — an up-to-date NVIDIA driver is enough (`nvidia-smi` should work).

**VRAM:** do not load multiple OCR models into GPU memory at once — initialize one engine at a time and release VRAM before switching.

**What needs the GPU:** TrOCR / EasyOCR / PaddleOCR (and any deep fine-tuning). The sklearn/XGBoost router itself is small and trains fine on CPU.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync
```

Place IAM dataset files under `datasets/IAM/` (raw files are gitignored).

## Status

Early scaffold — implementation in progress.
