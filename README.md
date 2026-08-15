# Adaptive OCR Router

A regression-based adaptive multi-OCR framework for handwritten document recognition. Instead of always running every OCR engine on every image, this system predicts each engine's expected error rate from cheap image features and routes to only the engine(s) likely to perform best — matching near-best-engine accuracy at a fraction of the compute cost of naive ensembling.

Built as the implementation behind the paper *"Learning to Route: A Regression-Based Adaptive Multi-OCR Framework for Handwritten Document Recognition."*

## Why

Different OCR engines fail differently. Classical engines (Tesseract, PaddleOCR) rely on threshold-based detection and are sensitive to noise and lighting; transformer-based engines (TrOCR) are far more accurate on clean, in-distribution handwriting but aren't immune to heavy blur or lighting degradation. Running every engine on every image and voting is expensive and — as shown in this project's evaluation — can actually perform worse than the single best engine, since weaker engines' errors can outvote a stronger engine's correct output.

This project trains a lightweight router that predicts per-engine CER (Character Error Rate) from six classical OpenCV features, selects the most promising engine(s) before running any OCR, and fuses outputs only when genuinely uncertain between two close candidates.

**Headline result:** on a 720-image held-out test set, the router achieves CER **0.1273** — within 0.0037 of the best single engine (TrOCR-only, CER **0.1236**) — while invoking an average of only **1.03** engines per image, versus a naive run-all-and-vote ensemble that is both 3× slower and less accurate (CER **0.1985**).

## Pipeline

```
Teklia/IAM-line (Hugging Face)
        │
        ▼
 Dataset loader ──► images/*.png + ground_truth.csv
        │
        ▼
 Synthetic degradation (6 types × {moderate, severe})
        │
        ▼
 OpenCV feature extraction  +  OCR engines (Tesseract, PaddleOCR, TrOCR)
        │
        ▼
 Router training table (features + per-engine CER)
        │
        ▼
 Multi-output RandomForest regressor (sample-weighted for class imbalance)
        │
        ▼
 Inference: features → predicted CER per engine → select top-1/2 → OCR → fuse
        │
        ▼
 Evaluation: CER / WER / time, fusion quality, SHAP / residual diagnostics
```

## Repo structure

```
datasets/
  IAM/            IAM handwriting lines (loader + local cache)
  custom/         Synthetically degraded IAM lines
features/         OpenCV image feature extraction (blur, contrast, noise, skew, stroke density, illumination)
models/           Per-engine OCR wrappers (Tesseract, PaddleOCR, EasyOCR, TrOCR) — shared {text, confidence} interface
router/           Dataset builder, training, tuning, inference-time router, evaluation, SHAP/XAI
fusion/           Confidence-weighted fusion and majority-vote logic
evaluation/       CER / WER metrics
docs/             Method / codebase notes for the paper
app/              FastAPI backend (planned)
frontend/         UI (planned)
results/          Evaluation CSVs, figures, and the paper-figure/table indices
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/silyones/adaptive-ocr-router.git
cd adaptive-ocr-router   
uv sync
```

(`git clone <url> my-folder` if you want a different directory name, then `cd my-folder`.)

Tesseract itself must be installed separately as a system binary (`pytesseract` is only the Python bridge).

**Hardware note:** developed and tested on an RTX 4050 laptop GPU (6 GB VRAM). Do not load PaddleOCR, EasyOCR, and TrOCR into GPU memory simultaneously — engines are run sequentially by design.

## Usage

### 1. Download the base dataset

```bash
uv run python datasets/IAM/load_iam.py
```

### 2. Generate the degraded training corpus

```bash
uv run python datasets/custom/augment_iam.py --source-limit 300 --force
```

### 3. Build the router training table

Features + per-engine CER; long-running, checkpointed and crash-resilient:

```bash
uv run python router/run_until_done.py --dataset custom --max-images-per-run 300 --checkpoint-every 25 --engines tesseract,paddle,trocr
```

### 4. Train the router

```bash
uv run python router/train_router.py --data custom --sample-weight
```

### 5. Route a single image

```bash
uv run python router/router.py --image path/to/image.png
```

### 6. Reproduce the full evaluation suite

```bash
uv run python router/evaluate_final_comparison.py
uv run python router/evaluate_fusion.py
uv run python router/evaluate_router.py --model-variant balanced   # residuals + SHAP
```

## Model variants

Two trained configurations are published, reflecting an explicit accuracy/robustness trade-off:


| Variant                | Config                                 | Overall ranking acc. | Minority-case ranking acc. | Use case                                                 |
| ---------------------- | -------------------------------------- | -------------------- | -------------------------- | -------------------------------------------------------- |
| **balanced** (default) | n=200, depth=None, leaf=1, weight≈18.8 | 93.47%               | 34.88%                     | Best overall CER/cost — used for the headline comparison |
| **minority_optimized** | n=100, depth=10, leaf=5, weight=40     | 89.72%               | 44.19%                     | Best recognition of hard, non-TrOCR-optimal cases        |


Select via `--model-variant balanced` / `--model-variant minority_optimized` in `router/router.py`.

## Results

Full tables, figures, and per-figure explanations are in `results/paperimages.md`, `results/paperimagesexp.md`, and `results/resulttable.md`, generated directly from saved evaluation artifacts (no invented numbers).


| Method                       | CER    | WER    | Avg time (s) | Avg #engines |
| ---------------------------- | ------ | ------ | ------------ | ------------ |
| Tesseract-only               | 0.7955 | 1.0186 | 0.627        | 1.00         |
| Paddle-only                  | 0.7554 | 0.9564 | 1.857        | 1.00         |
| TrOCR-only                   | 0.1236 | 0.1932 | 1.220        | 1.00         |
| Run-all + majority-vote      | 0.1985 | 0.2959 | 3.704        | 3.00         |
| Regression router (balanced) | 0.1273 | 0.2002 | 1.781        | 1.03         |


## Tech stack

Python 3.11 · uv · OpenCV · pytesseract · PaddleOCR · Transformers/PyTorch (TrOCR) · scikit-learn · XGBoost · SHAP · jiwer / rapidfuzz · pandas · matplotlib/seaborn · FastAPI (planned deployment)