# Paper figure index

Curated index of figures under `results/` for the adaptive OCR router project.
Filenames are unchanged; numbering below is the suggested paper order.

---

## Figure 1: Engine CER — clean IAM vs custom degraded
![Engine CER clean vs degraded](./fig1_engine_cer_clean_vs_degraded.png)
**What it shows:** Mean Character Error Rate for Tesseract, Paddle, and TrOCR on clean IAM handwriting lines versus the multi-severity custom degraded set.
**Suggested use:** Results / dataset baseline — establishes that TrOCR dominates clean text and that all engines degrade under custom corruptions.

---

## Figure 2: TrOCR CER vs degradation severity
![TrOCR CER vs severity](./fig2_trocr_cer_vs_severity.png)
**What it shows:** TrOCR mean CER across original, moderate, and severe settings for each degradation type on the custom IAM-derived set.
**Suggested use:** Results / degradation analysis — shows which corruptions (e.g. blur, lighting) hurt TrOCR most.

---

## Figure 3: Augmentation preview collage
![Augmentation preview](./augmentation_preview.png)
**What it shows:** Visual collage of example degraded IAM line images produced by the custom augmentation pipeline.
**Suggested use:** Methods / dataset construction — illustrates the look of the degraded training and test images.

---

## Figure 4: Degradation debug grid (multi-image QA)
![Degradation debug grid](./degradation_debug_grid.png)
**What it shows:** Side-by-side grid of original and severely degraded samples used while validating augmentation strength.
**Suggested use:** Methods / appendix — qualitative check that degradations are visible but still readable in principle.

---

## Figure 5: Ranking accuracy — weighted vs unweighted training
![Ranking accuracy weighted vs unweighted](./fig4_ranking_acc_weighted_vs_unweighted.png)
**What it shows:** Custom-test ranking accuracy for the real RandomForest router versus the trivial always-TrOCR baseline, overall and minority-only, under unweighted and sample-weighted training.
**Suggested use:** Results / router training — motivates sample weighting as the lever that lifts minority recall.

---

## Figure 6: Minority routing by degradation type
![Minority by degradation type](./fig5_minority_by_degradation_type.png)
**What it shows:** Counts of correctly versus incorrectly routed minority (non-TrOCR-win) custom test cases, broken down by degradation type.
**Suggested use:** Results / limitations — shows where the router recovers hard cases (e.g. lighting) and where it still fails (e.g. blur).

---

## Figure 7: RF vs XGB × old-6 vs new-10 minority accuracy
![RF XGB feature minority accuracy](./fig7_rf_xgb_feature_minority_acc.png)
**What it shows:** Four-way comparison of minority-only ranking accuracy for RandomForest versus XGBoost under the original 6-D and expanded 10-D feature sets (sample-weighted custom training).
**Suggested use:** Results / model selection — supports keeping RF + original 6 features as the default.

---

## Figure 8: Top-8 RF hyperparameter configs by minority accuracy
![RF tuning top-8 minority](./fig8_rf_tuning_top8_minority.png)
**What it shows:** Top-8 RandomForest hyperparameter and minority-weight configurations by minority-only ranking accuracy (baseline 34.88% shown as a dashed line).
**Suggested use:** Results / hyperparameter tuning — documents the path from balanced (34.88%) to minority_optimized (44.19%).

---

## Figure 9: Minority / overall accuracy vs sample-weight multiplier
![Minority accuracy vs weight](./fig14_minority_acc_vs_weight.png)
**What it shows:** From `router_tuning_grid.csv`, mean and best minority ranking accuracy (and overall accuracy) as a function of the minority sample-weight multiplier.
**Suggested use:** Results / discussion of the accuracy–fairness tradeoff — heavier minority weights raise hard-case recall while overall accuracy flattens or falls for the best-minority configs.

---

## Figure 10: Main comparison — CER and average time
![Main comparison CER and time](./fig3_main_comparison_cer_time.png)
**What it shows:** Held-out custom test comparison (n=720): mean CER bars for single engines, majority vote, and the weighted regression router, with average inference time overlaid.
**Suggested use:** Results / main comparison (Section 13) — headline cost–quality table for the balanced router.

---

## Figure 11: Fusion evaluation by fuse mode
![Fusion eval by mode](./fig6_fusion_eval_by_mode.png)
**What it shows:** Mean CER for fused output, higher-confidence single engine, and best-actual ceiling, split by `confidence_fallback` versus `token_fuse` modes.
**Suggested use:** Results / fusion — shows the similarity guard makes fusion safe but not a CER win over confidence alone.

---

## Figure 12: Residual plots — predicted vs actual CER
![Residual plots](./fig9_residual_plots.png)
**What it shows:** Scatter of predicted versus actual CER on the custom test set for Tesseract, Paddle, and TrOCR under the balanced RF router, with a y=x reference line on each subplot.
**Suggested use:** Results / model diagnostics (XAI check #4) — confirms predictions track the diagonal rather than collapsing to a flat mean band.

---

## Figure 13: Engine-choice confusion matrix
![Engine choice confusion](./fig13_engine_choice_confusion.png)
**What it shows:** Counts of true best engine (argmin actual CER) versus predicted best engine (argmin predicted CER) for the balanced router on the custom test set (overall ranking accuracy 93.47%).
**Suggested use:** Results / routing behavior — visualizes majority TrOCR dominance and the minority recovery / false-alarm cells.

---

## Figure 14: SHAP summary — Tesseract CER
![SHAP summary Tesseract](./fig10_shap_summary_tesseract.png)
**What it shows:** SHAP beeswarm summary for the Tesseract RandomForest head: which of the six OpenCV features drive predicted Tesseract CER on the test set.
**Suggested use:** Discussion / interpretability — Tesseract CER is driven most by noise and illumination.

---

## Figure 15: SHAP summary — Paddle CER
![SHAP summary Paddle](./fig10_shap_summary_paddle.png)
**What it shows:** SHAP beeswarm summary for the Paddle RandomForest head over the same six features.
**Suggested use:** Discussion / interpretability — Paddle CER is driven most by noise and contrast.

---

## Figure 16: SHAP summary — TrOCR CER
![SHAP summary TrOCR](./fig10_shap_summary_trocr.png)
**What it shows:** SHAP beeswarm summary for the TrOCR RandomForest head over the same six features.
**Suggested use:** Discussion / interpretability — TrOCR CER is driven most by stroke_density, then contrast and noise (blur is weaker globally than earlier qualitative intuition suggested).

---

## Figure 17: SHAP dependence — TrOCR CER vs stroke_density
![SHAP dependence TrOCR stroke_density](./fig11_shap_dependence_trocr_stroke_density.png)
**What it shows:** SHAP dependence plot for the single most important TrOCR feature (`stroke_density`): how that feature’s SHAP contribution to predicted TrOCR CER varies with feature value.
**Suggested use:** Discussion / interpretability — primary TrOCR dependence relationship from global SHAP ranking.

---

## Figure 18: SHAP dependence — TrOCR CER vs blur
![SHAP dependence TrOCR blur](./fig11_shap_dependence_trocr_blur.png)
**What it shows:** SHAP dependence plot of predicted TrOCR CER against the blur feature (requested case; globally weaker than stroke_density for this model).
**Suggested use:** Discussion / interpretability — compares the blur story from degradation analysis against SHAP’s global ranking.

---

## Figure 19: SHAP case study — correct minority (tesseract) prediction
![SHAP case study correct minority](./fig12_shap_case_study_correct_minority_prediction.png)
**What it shows:** SHAP waterfall for one correctly routed minority test image (`train_0122_blur_severe.png`) explaining the predicted Tesseract CER when the router correctly prefers Tesseract over TrOCR.
**Suggested use:** Discussion / case study — concrete “why this image” explanation for a successful hard-case routing decision.

---

## Appendix — per-image degradation QA (not main paper figures)

These PNGs support Methods QA / appendix only; they are listed so the `results/` directory is fully indexed.

### Appendix A1: degradation_debug_train_0080.png
![degradation_debug_train_0080](./degradation_debug_train_0080.png)
**What it shows:** Debug panel for IAM line `train_0080` under the degradation tooling.
**Suggested use:** Appendix / augmentation QA.

### Appendix A2: degradation_debug_train_0080_blur_sweep.png
![degradation_debug_train_0080_blur_sweep](./degradation_debug_train_0080_blur_sweep.png)
**What it shows:** Blur severity sweep for `train_0080`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A3: degradation_debug_train_0080_severe.png
![degradation_debug_train_0080_severe](./degradation_debug_train_0080_severe.png)
**What it shows:** Severe degradations for `train_0080`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A4: degradation_debug_train_0092.png
![degradation_debug_train_0092](./degradation_debug_train_0092.png)
**What it shows:** Debug panel for `train_0092`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A5: degradation_debug_train_0092_blur_sweep.png
![degradation_debug_train_0092_blur_sweep](./degradation_debug_train_0092_blur_sweep.png)
**What it shows:** Blur severity sweep for `train_0092`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A6: degradation_debug_train_0092_severe.png
![degradation_debug_train_0092_severe](./degradation_debug_train_0092_severe.png)
**What it shows:** Severe degradations for `train_0092`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A7: degradation_debug_train_0152.png
![degradation_debug_train_0152](./degradation_debug_train_0152.png)
**What it shows:** Debug panel for `train_0152`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A8: degradation_debug_train_0152_blur_sweep.png
![degradation_debug_train_0152_blur_sweep](./degradation_debug_train_0152_blur_sweep.png)
**What it shows:** Blur severity sweep for `train_0152`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A9: degradation_debug_train_0152_severe.png
![degradation_debug_train_0152_severe](./degradation_debug_train_0152_severe.png)
**What it shows:** Severe degradations for `train_0152`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A10: degradation_debug_train_0189.png
![degradation_debug_train_0189](./degradation_debug_train_0189.png)
**What it shows:** Debug panel for `train_0189`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A11: degradation_debug_train_0189_blur_sweep.png
![degradation_debug_train_0189_blur_sweep](./degradation_debug_train_0189_blur_sweep.png)
**What it shows:** Blur severity sweep for `train_0189`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A12: degradation_debug_train_0189_severe.png
![degradation_debug_train_0189_severe](./degradation_debug_train_0189_severe.png)
**What it shows:** Severe degradations for `train_0189`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A13: degradation_debug_train_0251.png
![degradation_debug_train_0251](./degradation_debug_train_0251.png)
**What it shows:** Debug panel for `train_0251`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A14: degradation_debug_train_0251_blur_sweep.png
![degradation_debug_train_0251_blur_sweep](./degradation_debug_train_0251_blur_sweep.png)
**What it shows:** Blur severity sweep for `train_0251`.
**Suggested use:** Appendix / augmentation QA.

### Appendix A15: degradation_debug_train_0251_severe.png
![degradation_debug_train_0251_severe](./degradation_debug_train_0251_severe.png)
**What it shows:** Severe degradations for `train_0251`.
**Suggested use:** Appendix / augmentation QA.

---

## Regeneration

```bash
# Main paper figs 1–8 (pre-existing pipeline)
uv run python router/make_paper_plots.py

# Residuals + SHAP + confusion + weight curve (figs 9–14 artifacts)
uv run python router/evaluate_router.py --model-variant balanced
```
