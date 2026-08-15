# Results table explanations

Companion to `resulttable.md`. Table numbers and titles match that file so they can be cross-referenced while writing. Each note covers what is measured, how it was produced, the takeaway, and the natural paper section.

---

## Table 1: Engine baselines — clean IAM vs custom degraded

**What it measures.** Corpus-level OCR quality for Tesseract, Paddle, and TrOCR on (i) the full clean Teklia/IAM-line training table and (ii) the custom moderate/severe degraded set. Exact match is the share of lines with CER = 0; lowest-CER share is how often each engine is the empirical winner.

**How it was generated.** Aggregated from `router/router_training_data.csv` and `router/router_training_data_custom.csv` (feature + CER labels produced by `build_router_dataset.py`). WER is absent because those CSVs store CER only.

**Takeaway.** On clean IAM, TrOCR dominates (mean CER 0.0234; 99.82% lowest-CER share). On custom degradations, TrOCR remains best on average (0.1263 CER; 94.56% wins) but classical engines pick up a non-trivial minority of wins (Tesseract 3.86%, Paddle 1.58%)—the regime that motivates routing.

**Paper section.** Results — dataset / engine baseline. Optionally Methods for corpus description.

---

## Table 2: Degradation severity sweep — TrOCR mean CER

**What it measures.** How TrOCR CER changes from the matched clean original through moderate to severe intensity, separately for each synthetic degradation family.

**How it was generated.** Custom rows tagged by filename (`{base}_{type}_{severity}`); originals looked up by IAM stem in the clean training table. Each cell averages 300 images.

**Takeaway.** Severe **blur** and **lighting** are the main TrOCR killers (0.55 and 0.37 CER). Noise, skew, and downscale hurt less; jpeg barely moves TrOCR (severe even slightly below original on this sample). This justifies keeping moderate/severe labels and dropping mild.

**Paper section.** Results — degradation analysis. Supports Discussion of when a transformer OCR fails.

---

## Table 2b: Severity sweep — all engines (moderate / severe)

**What it measures.** Same custom cells as Table 2, but mean CER for all three engines.

**How it was generated.** Same custom training CSV grouped by degradation type and severity.

**Takeaway.** Classical engines are already weak at moderate severity (often CER &gt; 0.6). Under severe blur/noise they approach CER ≈ 1, while TrOCR still wins many noise/jpeg cells. Routing value appears where TrOCR collapses (blur/lighting severe) and a classical engine is relatively less bad—not where all three fail equally.

**Paper section.** Results — degradation analysis (supplement to Table 2). Limitations if claiming engine specialization.

---

## Table 3: Router ranking — real RF vs Dummy vs always-TrOCR

**What it measures.** Whether the multi-output RF ranks engines correctly (argmin predicted CER vs argmin actual CER), overall and on the minority (non-TrOCR-win) slice, with and without minority sample weights. DummyRegressor(mean) and trivial always-TrOCR are baselines.

**How it was generated.** Unweighted metrics from `router_model_custom.joblib`; sample-weighted from `router_model_custom_weighted.joblib` / balanced artifact; Dummy/Trivial recomputed on the identical `test_size=0.2`, `random_state=42` custom split. Minority n = 43.

**Takeaway.** Overall accuracy is dominated by the 94% TrOCR-win majority—Dummy and always-TrOCR already score ~94% overall. The scientifically meaningful gap is minority ranking: unweighted real RF **23.26%** vs weighted **34.88%**, while baselines stay at **0%** on minority by construction. Weighting costs ~0.7 pp overall (94.17 → 93.47).

**Paper section.** Results — router training. Discussion of class imbalance; Limitations (n = 43 minority).

---

## Table 4: RF vs XGBoost × old-6 vs new-10 features

**What it measures.** Minority and overall ranking accuracy (plus per-engine MAE) for four model×feature combinations under sample-weighted custom training.

**How it was generated.** `train_router.py --compare-models`; saved as `results/model_feature_comparison.csv`.

**Takeaway.** **RF + original 6 features** wins minority ranking (34.88%). Adding layout features or switching to XGBoost improves some MAEs / overall ranking but **hurts** minority recall (down to 20.9–27.9%). Defaults therefore lock to RF + old-6.

**Paper section.** Results — ablation / model selection. Discussion: more features ≠ better ranking on rare hard cases.

---

## Table 5: RF hyperparameter tuning — balanced vs minority_optimized

**What it measures.** Ranking tradeoff between the published default (**balanced**) and the grid-search champion on minority accuracy (**minority_optimized**), plus the top-5 grid rows.

**How it was generated.** Full grid in `results/router_tuning_grid.csv` (`tune_router.py`). Balanced metrics from the sample-weighted RF joblib; minority_optimized from the best grid row / `router_model_minority_optimized.joblib`.

**Takeaway.** Pushing minority from 34.88% → 44.19% drops overall ranking 93.47% → 89.72%. Heavier minority weights and shallower/leafier trees buy hard-case recall at majority cost. Section 13 should default to balanced for headline CER.

**Paper section.** Results — hyperparameter study. Discussion of the accuracy–fairness (majority vs minority) tradeoff.

---

## Table 6: Main comparison (Section 13)

**What it measures.** End-to-end mean CER, WER, wall time, and average engines invoked for single engines, run-all majority vote, and both router variants on the custom held-out test set (n = 720).

**How it was generated.** `evaluate_final_comparison.py --both-variants` (engines run once per image; both routers scored on the same OCR outputs). Summaries: `final_comparison_balanced.csv`, `final_comparison_minority_optimized.csv`.

**Takeaway.** TrOCR-only has the best CER (0.1236). The **balanced** router is close (0.1273) at **1.03** engines—far cheaper than vote (0.1985 CER @ 3 engines). **minority_optimized** worsens CER to 0.1418 despite better minority ranking. The claim is cost-aware near-TrOCR quality, not beating TrOCR absolute CER.

**Paper section.** Results — main comparison (core table). Discussion of efficiency; Limitations (small CER gap vs TrOCR-only; timing hardware-dependent).

---

## Table 7: Fusion evaluation — fused vs single vs best-actual ceiling

**What it measures.** On predicted close-calls (top-2 predicted CER gap &lt; 0.05), whether confidence fusion beats the higher-confidence single engine or matches the best actual engine, stratified by `confidence_fallback` vs `token_fuse`.

**How it was generated.** `evaluate_fusion.py` → `results/fusion_evaluation.csv` (n = 102; similarity threshold 0.6).

**Takeaway.** Mean fused CER **equals** mean single CER (0.7208); fusion never beats single (0%). Under the similarity guard, fusion is a **safety** mechanism: dissimilar texts take the full higher-confidence string. The 17 `token_fuse` rows sit at CER 1.0 on both fused and single—consistent with empty OCR on both sides, not fusion destroying good text.

**Paper section.** Results — fusion. Discussion/Limitations: fusion does not improve CER; guard prevents incoherent blends.

---

## Table 8: Minority-case routing by degradation type

**What it measures.** Among the 43 minority test rows, how often the sample-weighted RF predicts the correct non-TrOCR winner, broken down by degradation type from the filename.

**How it was generated.** Same split and weighted model as Table 3 / fig5 (`router_model_custom_weighted.joblib` + custom CSV/paths).

**Takeaway.** Recovery is type-conditional: **lighting** 11/17 correct (64.7%); **blur** only 4/20 (20%); skew/noise/downscale cells are tiny and mostly misses. “34.88% minority accuracy” is not uniform competence across degradations.

**Paper section.** Results / Limitations — hard-case analysis. Discussion of where OpenCV features help (lighting) vs fail (blur).

---

## Suggested order in the paper

1. Table 1 (baselines) → Table 2 / 2b (degradations)  
2. Table 3–5 (router training, ablations, tuning)  
3. Table 6 (main comparison)  
4. Table 7 (fusion)  
5. Table 8 (minority limitations)
