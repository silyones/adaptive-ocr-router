# Adaptive OCR Router — Codebase Explanation (Proposed Method Source)

This document walks through the `adaptive-ocr-router` codebase in **pipeline order**. It is written as source material for an IEEE-style *Proposed Method* section: technical, precise, and organized by stage rather than as a changelog. Design decisions discovered during development are woven into each stage where they belong.

**System goal.** Given a handwritten line image, cheaply extract OpenCV features, predict per-engine Character Error Rate (CER) with a multi-output regressor, optionally run one or two OCR engines, and fuse close-call outputs—so that accuracy stays near TrOCR while average OCR cost stays near one engine.

**High-level pipeline.**

```
Teklia/IAM-line  →  PNG + ground-truth CSV
        ↓
Augment (6 degradation types × {moderate, severe})  →  custom corpus
        ↓
Feature extract + run OCR engines  →  router training table (features, CER_*)
        ↓
Train MultiOutput RandomForest (± sample weights, ± HP sweep)
        ↓
Inference: features → predicted CER → select top-1/2 → OCR → fuse
        ↓
Evaluate (CER/WER/time, fusion, SHAP/residuals)
```

---

## 1. Dataset acquisition (Teklia / IAM-line)

### Problem

Handwriting OCR needs a public, line-level corpus with transcriptions. The project standardizes on the Hugging Face dataset `Teklia/IAM-line` so every downstream stage shares one on-disk layout.

### Implementation

Module: `datasets/IAM/load_iam.py`.

- Entry point: `load_iam(*, force: bool = False) -> Path`.
- Loads `DATASET_ID = "Teklia/IAM-line"` with Hugging Face `datasets.load_dataset`.
- Iterates splits `("train", "validation", "test")`.
- For each sample, reads `sample["image"]` (PIL) and `sample["text"]`, writes a PNG under `datasets/IAM/images/{split}_{idx:0Nd}.png` (zero-padded index), and appends a CSV row.

**Import isolation.** The repository’s top-level `datasets/` package can shadow the Hugging Face `datasets` library. Before importing HF, the loader strips the repo root from `sys.path` so `from datasets import load_dataset` resolves to the installed package.

**Caching.** If `datasets/IAM/ground_truth.csv` already exists and `force=False`, download is skipped. `--force` deletes `images/` and the CSV, then rebuilds.

### Inputs / outputs

| Artifact | Location | Schema |
|----------|----------|--------|
| Images | `datasets/IAM/images/*.png` | RGB/gray line crops |
| Labels | `datasets/IAM/ground_truth.csv` | `image_path` (posix path relative to IAM root, e.g. `images/train_0000.png`), `text` |

### Design notes

Local caching avoids re-downloading a multi-gigabyte HF corpus. Relative paths keep the CSV portable across machines. This clean IAM corpus is known to be extremely TrOCR-dominated (~99.8% of lines have TrOCR as the lowest-CER engine), which motivates the custom degradation stage rather than training a router on clean IAM alone.

---

## 2. OCR engine wrappers (shared interface)

### Problem

Routing and labeling require a uniform way to call heterogeneous OCR systems and obtain both a transcription and a confidence suitable for fusion.

### Implementation

Modules under `models/`: `tesseract.py`, `paddle.py`, `trocr.py`, and `easyocr.py`. The live routing and dataset-build path uses **Tesseract, PaddleOCR, and TrOCR only**. EasyOCR exists as a compatible wrapper but is not wired into `build_router_dataset.py` or `router/router.py` (VRAM and engineering scope).

**Shared contract.** Each `run_*(image_path: str) -> dict` returns:

```text
{"text": str, "confidence": float}   # confidence on a 0–100 scale
```

Missing or undefined confidence is treated as `0.0` by fusion (so the other side wins on disagreement).

| Engine | Function | How text/confidence are obtained | Runtime notes |
|--------|----------|----------------------------------|---------------|
| Tesseract | `run_tesseract` | `pytesseract.image_to_string` for text; mean of `image_to_data` word confidences with `conf != -1` | CPU; optional Windows binary path under Program Files |
| PaddleOCR | `run_paddle` | Lazy singleton `PaddleOCR(lang="en", show_log=False)`; mean of line confidences from `ocr.ocr()`, scaled ×100 if reported in \[0,1\] | GPU/CPU via Paddle; do not co-resident-load with TrOCR on 6 GB VRAM |
| TrOCR | `run_trocr` | `microsoft/trocr-base-handwritten` via Hugging Face Transformers; `generate(..., max_new_tokens=128, output_scores=True)`; confidence = mean token softmax ×100 | CUDA if available; `torch.cuda.empty_cache()` after each call |
| EasyOCR | `run_easyocr` | Lazy `easyocr.Reader(["en"])`; mean detection confidence ×100 | Same VRAM caution; unused in router path |

Paddle and EasyOCR modules call a small `_unshadow_local_wrappers()` helper so running `python models/paddle.py` does not import the local file instead of the installed package.

### Design notes

- **Sequential execution** in the router (never parallel engines) is intentional for consumer GPUs (documented for RTX-class 6 GB cards).
- Document-level mean confidence (not per-token OCR scores) is what fusion attaches to every token—an explicit limitation of the wrappers that still enables pairwise confidence arbitration.
- TrOCR is the accuracy baseline and the majority “true best” engine; classical engines exist to cover degradation regimes where transformers fail.

---

## 3. OpenCV image feature extraction

### Problem

The router must decide *before* running expensive OCR. Features must be cheap, deterministic, and computed without neural networks.

### Implementation

Module: `features/image_features.py`.

Public API: `extract_features(image_path: str) -> dict[str, float]`.

Images are loaded grayscale via `cv2.imread(..., IMREAD_GRAYSCALE)`.

#### Original six features (`FEATURE_KEYS_OLD`) — default for the published router

| Key | Function | Algorithm |
|-----|----------|-----------|
| `blur` | `_blur` | Variance of Laplacian: `cv2.Laplacian(gray, CV_64F).var()` (lower ⇒ blurrier) |
| `contrast` | `_contrast` | Standard deviation of gray intensities |
| `noise` | `_noise` | Variance of residual `gray − GaussianBlur(gray, (5,5), σ=0)` |
| `skew` | `_skew` | Adaptive Gaussian threshold → Canny → `HoughLines` (threshold 80); median line angle clamped to ±45°; fallback `minAreaRect` on largest contour |
| `stroke_density` | `_stroke_density` | Otsu binarization with ink as foreground (`THRESH_BINARY_INV + OTSU`); ink pixels / total pixels |
| `illumination` | `_illumination` | Mean gray intensity in \[0, 255\] |

#### Extended four features (`FEATURE_KEYS_NEW`) — evaluated, not default

| Key | Algorithm (summary) |
|-----|---------------------|
| `text_density` | Filtered connected-component ink area / image area |
| `avg_char_height` | Mean `CC_STAT_HEIGHT` of character-like components |
| `line_spacing_estimate` | Row-ink projection, smoothed, mean gap between peaks |
| `aspect_ratio` | Image width / height |

`FEATURE_KEYS` concatenates old + new (10 dims). Training defaults to `--feature-set old` (6 dims) after ablation (Section 7).

### Design notes

Features are classical signal/geometry proxies for the degradations the augmenter injects (blur, noise, lighting, skew, resolution, compression). The four layout features were hypothesized to help minority routing; empirical comparison showed they **hurt** minority ranking accuracy under sample weighting, so inference stays on the original six.

---

## 4. Evaluation metrics (CER / WER)

### Problem

Engine labels for supervision and all reported tables need standard string-error metrics against ground-truth transcriptions.

### Implementation

- `evaluation/cer.py` — `calculate_cer(ground_truth, prediction) -> float`
- `evaluation/wer.py` — `calculate_wer(ground_truth, prediction) -> float`

Both normalize `None` to `""`. Primary computation uses **jiwer** (`jiwer.cer` / `jiwer.wer`). A **rapidfuzz** Levenshtein cross-check (characters for CER; whitespace tokens for WER) warns if the absolute difference exceeds `1e-9`. Empty reference: score is `0.0` if prediction is also empty, else `1.0`.

### Inputs / outputs

| Input | Output |
|-------|--------|
| Ground-truth string, hypothesis string | Scalar in \[0, ∞) theoretically; typically \[0, 1+] for CER/WER on this data |

### Design notes

Dual-library checking catches silent API mismatches. CER is the regression target for the router (`CER_tesseract`, `CER_paddle`, `CER_trocr`). WER is reported in final comparison tables for readability but is not the training objective.

---

## 5. Degradation / augmentation pipeline

### Problem

Clean IAM does not create enough non-TrOCR winners for a router to learn from. Synthetic degradations must create real engine failures while remaining visually text-like.

### Implementation

Module: `datasets/custom/augment_iam.py`.

Entry: `augment_iam(source_limit=500, seed=42, force=False, ...)`.

- Reads IAM ground truth, optionally capped to `source_limit` source lines.
- For each source image and each degradation type × severity, writes a PNG and a CSV row copying the original transcription.

**Degradation types** (`DEGRADATION_TYPES`): `blur`, `noise`, `lighting`, `skew`, `downscale`, `jpeg`.

**Severities** (`SEVERITIES`): **`moderate` and `severe` only** (10 variants per source line).

| Type | Moderate | Severe | Operator |
|------|----------|--------|----------|
| blur | Gaussian ksize=21, σ=5 | ksize=35, σ=9 | `cv2.GaussianBlur` |
| noise | gauss σ=40 + 3% salt/pepper | σ=70 + 6% | additive noise |
| lighting | α∈\[0.30,0.45], β∈\[−50,40] | α∈\[0.15,0.25], β∈\[−70,55] | affine intensity |
| skew | ±20° | ±38° | PIL rotate, `expand=True`, white fill |
| downscale | scale 0.30 then up | 0.12 then up | resize |
| jpeg | quality 40 | quality 15 | encode/decode |

Filename convention: `{iam_stem}_{dtype}_{severity}.png` (e.g. `train_0122_blur_severe.png`).

### Inputs / outputs

| Artifact | Schema |
|----------|--------|
| `datasets/custom/images/*.png` | Degraded lines |
| `datasets/custom/ground_truth.csv` | `image_path`, `text`, `degradation_type`, `degradation_severity` |
| `results/augmentation_preview.png` | Qualitative collage |

### Design decisions

- **Why mild was removed.** An earlier three-tier sweep (mild / moderate / severe) showed mild intensities left TrOCR CER nearly unchanged relative to the original—labels that do not move engine rankings waste disk and dilute minority signal. Mild was dropped; only moderate/severe remain. Eval/plot regexes still accept `mild` for legacy files.
- **Skew uses PIL expand** so rotated glyphs are not cropped off-canvas (an early OpenCV-only rotate clipped characters and contaminated CER labels).
- Default `source_limit=500` yields on the order of 500×10 = 5000 candidates; the labeled custom training table used in experiments is 3600 clean rows after build (exact count depends on which sources completed).

---

## 6. Router training dataset builder

### Problem

Supervised routing needs, for each image: the six (or ten) features and the empirical CER of each engine against ground truth. Building that table is long, GPU-heavy, and crash-prone; it must be resumable.

### Implementation

Module: `router/build_router_dataset.py`.

Entry: `build_router_dataset(...)` (CLI wrapping the same).

**Engines.** `DEFAULT_ENGINES = ("tesseract", "paddle", "trocr")` map to columns `CER_tesseract`, `CER_paddle`, `CER_trocr`.

**Row schema.** `COLUMNS = [*FEATURE_KEYS, *CER_COLUMNS.values()]` — currently all ten feature keys plus three CERs. A sidecar file `{output}.paths` stores one relative `image_path` per CSV row so degradation metadata can be recovered without bloating the numeric table.

**Per-image procedure.**

1. Resolve image path from GT.
2. `extract_features(image)`.
3. For each requested engine still missing a CER: run wrapper, `calculate_cer(gt, text)`.
4. On OCR exception: log to `build_errors*.log`, store CER `1.0` (worst-case label), continue.

**Crash hardening and resume.**

- Broad `try/except` around each image (including `MemoryError`) so one bad sample never aborts the job.
- After batches: `gc.collect()` and `torch.cuda.empty_cache()`.
- Checkpoint every `--checkpoint-every` (default **50**) by rewriting CSV + `.paths`.
- Stop after `--max-images-per-run` (default **300**) with process exit code **42**; `router/run_until_done.py` relaunches with `--resume` until exit 0.
- **Per-engine resume:** existing rows are updated in place; only NaN CER columns for engines listed in `--engines` are filled (e.g. add TrOCR later without re-running Tesseract).
- **`--features-only --resume`:** backfill newly added feature columns without re-OCR (used when the four layout features were introduced).
- **`--force`:** wipe CSV/sidecar/checkpoints for a clean rebuild after regenerating images (prevents stale path contamination when the augmenter schema changes).

### Inputs / outputs

| Mode | GT | Default CSV | Error log |
|------|-----|-------------|-----------|
| `--dataset iam` | IAM GT | `router/router_training_data.csv` | `router/build_errors.log` |
| `--dataset custom` | custom GT | `router/router_training_data_custom.csv` | `router/build_errors_custom.log` |

### Design decisions

Exit-42 batching was introduced after long single-process runs fragmented RAM/VRAM and crashed mid-TrOCR. Per-engine resume was added when backfilling TrOCR after classical engines had already finished. Forced rebuilds followed a concrete incident where resume mixed **stale pre-severity filenames** with the new moderate/severe schema.

---

## 7. Router model (multi-output regression)

### Problem

Map image features to expected CER per engine, then choose `argmin` predicted CER as the routing decision. The learner must cope with extreme class imbalance: on custom data, TrOCR is still the true best engine on ~94% of test lines.

### Implementation

Module: `router/train_router.py`.

**Estimator.** `sklearn.multioutput.MultiOutputRegressor` wrapping:

- Default: `RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)` (unlimited depth, `min_samples_leaf=1`).
- Optional: `XGBRegressor` (`objective="reg:squarederror"`, `tree_method="hist"`).

**Targets.** `y = [CER_tesseract, CER_paddle, CER_trocr]`.

**Split.** `train_test_split(..., test_size=0.2, random_state=42)` — shared by training, diagnosis, final comparison, and SHAP.

**Data modes.** `--data iam | custom | combined`.

**Feature sets.** `--feature-set old` (6) or `new` (10). Default **old**.

**Inference rule (training metrics and runtime).** Predicted best engine = `argmin` over the three predicted CERs. Ranking accuracy = fraction of rows where predicted best equals true best.

**Sample weighting (`--sample-weight`).** Function `_minority_sample_weights`:

- Minority row: true best engine ≠ TrOCR (column index 2).
- `minority_weight = 1 / minority_fraction`; majority weight = `1.0`.
- Passed through `MultiOutputRegressor.fit(..., sample_weight=...)` into each forest.

On custom training folds this yields weight ≈ **18.8×** for minority rows.

**Baselines.** `DummyRegressor(strategy="mean")` and `TrivialAlwaysTrocr` (force predicted TrOCR CER to 0).

**Persisted joblib payload.**

```text
model, feature_cols, feature_set, model_kind, target_cols,
engine_names, data_mode, sample_weight, metrics
```

Default save path pattern: `router/router_model_{data}[_xgb][_feat10][_weighted].joblib`.

### Model selection outcomes (design history)

1. **Unweighted custom RF** achieved high overall ranking (~94%) but only ~23% minority ranking—barely better than useless on the rare hard cases.
2. **Sample weighting** lifted minority ranking to **~34.88%** at a small overall cost (**~93.47%**), establishing the “balanced” operating point.
3. **RF vs XGB × old-6 vs new-10** (sample-weighted custom): RF+old-6 won minority accuracy; XGB and/or 10-D features reduced minority recall. Defaults locked to RF + six features.
4. **Hyperparameter / weight sweep** (`router/tune_router.py`): grid over `n_estimators ∈ {100,200,400}`, `max_depth ∈ {None,10,20}`, `min_samples_leaf ∈ {1,3,5}`, fixed weight multipliers `{10, 18.8, 25, 40}`. Best minority config: **n=100, depth=10, leaf=5, weight=40 → 44.19% minority / 89.72% overall**.

### Named variants (current artifacts)

| Variant | File | Config | Role |
|---------|------|--------|------|
| **balanced** (default) | `router/router_model_balanced.joblib` | n=200, depth=None, leaf=1, weight≈18.8 | Best overall CER/time for Section 13 |
| **minority_optimized** | `router/router_model_minority_optimized.joblib` | n=100, depth=10, leaf=5, weight=40 | Best hard-case ranking |

On the same OCR pass (n=720): balanced router CER **0.1273** @ 1.03 engines; minority_optimized CER **0.1418** @ 1.07 engines; TrOCR-only CER **0.1236**. Inference defaults to **balanced** via `--model-variant`.

### Design notes

Regression-on-CER plus argmin is preferred over direct multi-class classification of the winning engine because it yields calibrated per-engine scores for close-call detection (`|CER₂−CER₁|`). The cost of that choice is that good MAE does not automatically imply good ranking on the minority—hence explicit minority metrics and sample weights.

---

## 8. Fusion system

### Problem

When two engines are close in predicted CER, running both can help—but naive token mixing of dissimilar OCR strings produces garbage (observed on close-call demos such as `train_0121`).

### Implementation

#### Pairwise confidence fusion — `fusion/confidence.py`

1. **`align_outputs(text_a, conf_a, text_b, conf_b)`**  
   Tokenize on whitespace; align with `difflib.SequenceMatcher`; attach each engine’s **document-level** confidence to every token from that engine.

2. **`text_similarity(text_a, text_b)`**  
   Token-level `SequenceMatcher.ratio` (not character-level). Character-level similarity falsely scored dissimilar strings like `Pacmillan al theguers` vs `Macmillan at the game .` at ~0.73; token-level scores them low.

3. **`fuse_by_confidence(..., similarity_threshold=0.6)`** — **similarity guard**:
   - If `similarity < 0.6` → mode **`confidence_fallback`**: return the **full** text of the higher-confidence engine (no blending).
   - Else → mode **`token_fuse`**: agreements kept; disagreements take the higher-confidence token (`_token_level_fuse`).

Returns `(text, info)` with `similarity`, `mode`, `winner`.

#### Majority vote — `fusion/voting.py`

`majority_vote(outputs, similarity_threshold=None)` for three or more engine dicts: column-wise token alignment with majority; ties broken by confidence. Length-2 lists delegate to confidence fusion; length-1 returns that text.

### Design decisions

The similarity guard was added after token-level fusion produced unreadable hybrids on dissimilar close calls. Systematic fusion eval (`evaluate_fusion.py`) later showed fused CER ≈ higher-confidence single CER under the guard, and that many `token_fuse` CER=1.0 rows were **already empty on both engines**—fusion was not destroying good text. Fusion is therefore framed as a **safety mechanism**, not an accuracy booster.

---

## 9. Inference-time router (`router/router.py`)

### Problem

Provide an end-to-end callable that turns one image path into routed OCR text using the trained model and fusion policy.

### Implementation

**Variant resolution.**

```text
MODEL_VARIANTS = {
  "balanced": router/router_model_balanced.joblib,
  "minority_optimized": router/router_model_minority_optimized.joblib,
}
DEFAULT_VARIANT = "balanced"
```

`resolve_model_path(model=None, variant="balanced")`; `--model` overrides the variant.

**Pipeline — `route_image(image_path, ..., closeness_threshold=0.05, similarity_threshold=0.6)`:**

1. `load_router` → joblib payload.
2. `predict_cers`: `extract_features` → select `feature_cols` from payload → `model.predict` → `{engine: pred_CER}`.
3. `select_engines`: sort by predicted CER; return top-1, or top-2 if `CER_second − CER_first ≤ closeness_threshold` (default **0.05**).
4. `run_engines`: call wrappers **sequentially** for chosen names only.
5. `fuse_outputs`: 1 engine → that text; 2 → `fuse_by_confidence`; 3+ → `majority_vote`.

**Return dict.** `image_path`, `predicted_cer`, `chosen_engines`, `engine_outputs`, `fused`, `fuse_info`, `text`.

CLI: `--image` (repeatable), `--model-variant`, `--model`, `--closeness-threshold`, `--similarity-threshold`.

### Design notes

Closeness threshold 0.05 was chosen as a small absolute CER gap for “uncertain ranking.” Defaulting inference to **balanced** keeps Section 13 headline numbers reproducible after the minority HP sweep produced a separate artifact.

---

## 10. SHAP / residual analysis (XAI)

### Problem

Validate that the regressor is not merely predicting the mean CER (project diagnostic checks), and explain which OpenCV features drive each engine’s predicted CER.

### Implementation

Module: `router/evaluate_router.py`, run on the **balanced** model and the same custom holdout split (`test_size=0.2`, `random_state=42`, n=720).

| Analysis | Method | Artifact |
|----------|--------|----------|
| Residuals | Scatter predicted vs actual CER per engine with y=x; health via correlation and `pred_std/true_std` | `results/fig9_residual_plots.png` |
| Global SHAP | `shap.TreeExplainer` on each `MultiOutputRegressor.estimators_[i]` (one RF per engine); beeswarm | `fig10_shap_summary_{tesseract,paddle,trocr}.png` |
| Dependence | SHAP dependence for TrOCR’s top feature (`stroke_density`) and for `blur` | `fig11_shap_dependence_trocr_*.png` |
| Case study | Waterfall on a correctly routed minority row (e.g. blur/severe where Tesseract wins) | `fig12_shap_case_study_*.png` |
| Confusion | True vs predicted argmin engine | `fig13_engine_choice_confusion.png` |
| Weight curve | Minority/overall ranking vs weight from `router_tuning_grid.csv` | `fig14_minority_acc_vs_weight.png` |

Empirically, residuals are **healthy** (not collapsed): TrOCR corr ≈ 0.75; Tesseract/Paddle ≈ 0.55–0.57. Global SHAP ranks **noise/illumination** highly for Tesseract, **noise/contrast** for Paddle, and **stroke_density/contrast/noise** for TrOCR—with **blur weaker globally** than severity-sweep intuition, which is expected when SHAP reflects population co-occurrence rather than isolated extreme blur.

---

## 11. Final evaluation and comparison scripts

### 11.1 Main method table — `router/evaluate_final_comparison.py`

**Purpose.** Section-style comparison on the custom held-out test set (same split as training).

**Methods.** Tesseract-only, Paddle-only, TrOCR-only, run-all + majority vote, regression router (one or both variants).

**Efficiency.** Each image runs Tesseract, Paddle, and TrOCR **at most once**; outputs are reused for all methods and for both router variants (`--both-variants`). Timings charge a method only for engines it would invoke (router time = feature+predict overhead + selected engines).

**Metrics.** Mean CER, WER, wall time, average number of engines.

**Outputs.** `results/final_comparison_balanced.csv`, `final_comparison_minority_optimized.csv`, `final_comparison.csv` (balanced headline copy), `final_comparison_detail_both.csv`.

**Batching.** `--max-images-per-run` + exit 42; wrapper `run_final_comparison_until_done.py`.

### 11.2 Fusion eval — `router/evaluate_fusion.py`

Selects custom rows whose **predicted** top-2 CER gap is below the closeness threshold; runs full `route_image`; compares fused CER to higher-confidence single and to best-actual CER; stratifies by `fuse_mode`. Output: `results/fusion_evaluation.csv`.

### 11.3 Hyperparameter sweep — `router/tune_router.py`

Grid search described in Section 7; writes `results/router_tuning_grid.csv` and `fig8_rf_tuning_top8_minority.png`; updates `router_model_minority_optimized.joblib` only if minority accuracy beats the 34.88% baseline.

### 11.4 Supporting diagnostics

- `diagnose_minority_cases.py` — minority ranking, true→pred confusion, degradation-type breakdown.
- `make_paper_plots.py` — figures 1–7 (and related) from on-disk CSVs.
- `debug_token_fuse_failures.py` — inspect empty-OCR fusion edge cases.

---

## 12. End-to-end data contracts (quick reference)

| Stage | Primary inputs | Primary outputs |
|-------|----------------|-----------------|
| `load_iam` | HF `Teklia/IAM-line` | `datasets/IAM/images/`, `ground_truth.csv` |
| `augment_iam` | IAM GT + images | `datasets/custom/images/`, `ground_truth.csv` |
| `extract_features` | image path | `dict` of 6 or 10 floats |
| `run_*` OCR | image path | `{text, confidence}` |
| `build_router_dataset` | GT CSV | `router_training_data*.csv` + `.paths` |
| `train_router` / `tune_router` | training CSV | `*.joblib` + metrics |
| `route_image` | image + joblib | final `text` + routing metadata |
| `evaluate_*` | joblib + GT | `results/*.csv`, `results/fig*.png` |

---

## 13. Method summary (paper-ready capsule)

The proposed system is a **cost-aware OCR router** for degraded handwriting lines. OpenCV features summarize blur, contrast, noise, skew, stroke density, and illumination. A **multi-output RandomForest** predicts CER for Tesseract, PaddleOCR, and TrOCR; the system runs the top-1 engine, or top-2 when predicted CERs are within 0.05, then applies **token-level confidence fusion guarded by a 0.6 token similarity threshold**. Training uses a **custom moderate/severe degradation corpus** derived from Teklia/IAM-line and **minority sample weights** so rare non-TrOCR winners are not ignored. Two published checkpoints encode the accuracy–recall tradeoff: a **balanced** default near TrOCR CER at ~1.03 engines, and a **minority-optimized** variant with higher hard-case ranking at worse overall CER. Residual and SHAP analyses confirm the regressor tracks actual CER structure and attributes predictions to interpretable image cues, while controlled severity sweeps remain the right tool for isolating single-degradation effects.

---

*Document generated from the repository implementation; regenerate figures and tables with the scripts named above. Do not treat this file as an automatic substitute for citing measured numbers from `results/`.*
