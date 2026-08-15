# Paper figure explanations

Extended captions for every figure indexed in `paperimages.md`, written as prose suitable for adapting into Results / Discussion. Numbering matches `paperimages.md`.

---

## Figure 1: Engine CER — clean IAM vs custom degraded

This grouped bar chart compares mean Character Error Rate (CER) for three OCR engines—Tesseract, Paddle, and TrOCR—on two corpora: clean IAM handwriting lines and the custom multi-severity degraded IAM set. The x-axis lists engines; the y-axis is mean CER; the two hue series distinguish Clean IAM from Custom degraded. The dominant pattern is that TrOCR is far more accurate than Tesseract or Paddle on both corpora, while every engine’s mean CER rises under custom degradations. That establishes the project’s operating regime: TrOCR is the default winner on most lines, but degradations create a non-trivial minority of cases where classical engines can beat it. A caveat is that these are corpus-level means, so they hide severity and type effects (visible later in Figure 2) and do not by themselves prove that a router can recover the minority cases.

---

## Figure 2: TrOCR CER vs degradation severity

This multi-panel (or multi-series) plot shows TrOCR’s mean CER as degradation intensity moves from original through moderate to severe, separately for each synthetic degradation family (blur, noise, lighting, skew, downscale, jpeg). The x-axis is severity; the y-axis is mean CER; separate lines or facets correspond to degradation types. The clear trend is that some families—especially blur and lighting—drive large CER increases at the severe setting, while others (e.g. mild geometric or compression effects) hurt TrOCR less. That implies TrOCR’s “always best” story on clean IAM does not survive all corruptions equally, which is exactly why routing is interesting. The limitation is that each curve isolates one degradation type at controlled intensity; real images can combine effects, and severity levels are discrete synthetic settings rather than a continuous physical scale, so the plot overstates purity of cause relative to population feature importance (see Figures 14–18).

---

## Figure 3: Augmentation preview collage

This figure is a visual collage of example line images after the custom augmentation pipeline, showing what “moderate” and “severe” corruptions look like in pixel space. There are no quantitative axes; panels are qualitative examples of blur, noise, lighting shifts, skew, downscaling, and compression. The pattern a reader should notice is that degradations are strong enough to be obvious to a human observer yet still resemble the kinds of capture failures a deployed OCR system might see. That supports the claim that the custom dataset is a meaningful stress test rather than a toy perturbation. The caveat is selection: collage images are illustrative, not a random sample, and visual severity does not map one-to-one onto CER for every engine.

---

## Figure 4: Degradation debug grid (multi-image QA)

This grid places original IAM lines beside their severely degraded counterparts to validate that the augmentation code applied the intended transforms. Rows or columns typically group source lines; cells show before/after appearance under different severe settings. The visible pattern is that transforms are applied consistently and remain recognizably text-bearing rather than destroyed into pure noise. That implies the training labels in `router_training_data_custom.csv` are conditioned on nontrivial but still OCR-relevant inputs. The limitation is that this is a Methods QA artifact: it does not quantify error rates, and a few extreme cells can look nearly unreadable even when mean CER across the full set remains finite.

---

## Figure 5: Ranking accuracy — weighted vs unweighted training

This comparison chart reports ranking accuracy (whether argmin of predicted CERs matches argmin of actual CERs) for the real RandomForest router versus a trivial always-TrOCR baseline, broken out by overall test accuracy and minority-only accuracy, under unweighted versus sample-weighted training. Axes are accuracy (percent or fraction); grouped bars or paired panels separate overall from minority and unweighted from weighted. The key pattern is that unweighted training already beats always-TrOCR on the small minority slice but only modestly, while sample weighting lifts minority ranking substantially (on the order of 23% → ~35%) at a small cost to overall accuracy. That implies class imbalance—not feature poverty alone—is a central reason the router under-serves non-TrOCR winners, and that reweighting is an effective, if imperfect, remedy. Caveats: minority cells are based on only ~43 test rows (~6% of 720), so percentage swings are noisy; and ranking accuracy is not the same as end-to-end fused CER in the Section 13 table.

---

## Figure 6: Minority routing by degradation type

This stacked or grouped bar chart counts correctly versus incorrectly routed minority test cases (true best engine ≠ TrOCR), split by degradation type extracted from image filenames. The x-axis is degradation type; the y-axis is count; colors distinguish correct from incorrect router decisions. The pattern is uneven recovery: some types (often lighting) show higher correct fractions, while others (often blur) remain mostly misses. That implies the router’s hard-case skill is type-conditional—OpenCV features and the learned mapping help more for some corruptions than others—so “minority accuracy” should not be read as uniform competence. Limitations include the tiny per-type counts (many bars are single-digit), possible filename-parsing “unknown” buckets, and the fact that correctness here is ranking correctness, not whether the final fused text beats TrOCR’s CER.

---

## Figure 7: RF vs XGB × old-6 vs new-10 minority accuracy

This four-way bar chart compares minority-only ranking accuracy for RandomForest versus XGBoost, each trained with either the original six OpenCV features or the expanded ten-feature set, all under sample-weighted custom training. The x-axis enumerates model×feature combinations; the y-axis is minority ranking accuracy. The striking pattern is that RF + old-6 wins on minority recall (~34.88%), while adding layout features and/or switching to XGBoost lowers minority accuracy even when overall ranking looks similar or slightly better. That implies more features and a stronger booster are not automatically better for the rare non-TrOCR-win regime that motivates routing. A caveat is that the comparison optimizes a single scalar (minority ranking) on one split; MAE improvements under the 10-D set do not translate into better argmin decisions on the hard minority, which is a known mismatch between regression fit and ranking utility.

---

## Figure 8: Top-8 RF hyperparameter configs by minority accuracy

This bar chart ranks the eight best RandomForest hyperparameter and minority-weight configurations from the tuning grid by minority-only ranking accuracy, with a dashed horizontal line at the prior balanced baseline (34.88%). The x-axis labels configs by `n_estimators`, `max_depth`, `min_samples_leaf`, and weight; the y-axis is minority accuracy. The pattern is a clear lift to ~44% minority accuracy for several shallow, leaf-constrained, high-weight configs, well above the baseline line. That implies the balanced default (n=200, unlimited depth, leaf=1, weight≈18.8) is not Pareto-optimal for hard-case recall, and that heavier minority weights plus regularization of tree complexity trade overall ranking for minority gains. Caveats: the chart shows only the top-8 by minority score, so it under-displays the accompanying overall-accuracy drop (documented separately in Figure 9 and the Section 13 dual-variant table); also, several configs tie near 44%, so “the” best model is partly a convention.

---

## Figure 9: Minority / overall accuracy vs sample-weight multiplier

This dual-axis line plot aggregates the RF tuning grid by minority sample-weight multiplier (10, 18.8, 25, 40). The shared x-axis is weight; one y-axis shows minority ranking accuracy (mean and best at that weight), the other shows overall ranking accuracy (mean and best). Series use solid versus dashed markers to separate max from mean. The visible trend is that minority accuracy rises monotonically with weight, while overall accuracy stays high in the aggregate “best overall at that weight” curve—even though the single config that maximizes minority at weight 40 is known to sit near 89.7% overall. That implies weight is a primary knob for hard-case recall, but “max overall among configs sharing a weight” is not the same as “overall of the best-minority config,” so readers must not treat the right-hand axis as the cost of the leftmost minority champion. The limitation is aggregation: other hyperparameters still vary within each weight bucket, and the plot does not show the CER table tradeoff (balanced 0.1273 vs minority_optimized 0.1418) directly.

---

## Figure 10: Main comparison — CER and average time

This main-results chart reports mean CER (bars) and average inference time (overlay) for Tesseract-only, Paddle-only, TrOCR-only, run-all majority vote, and the balanced regression router on the held-out custom test set (n=720). Methods sit on the x-axis; CER is the primary y-scale; time is a secondary visual encoding. The pattern is unambiguous: TrOCR-only has the best CER (~0.124); the balanced router is nearly as good (~0.127) while averaging ~1.03 engines; majority vote is both slower and worse (~0.198 CER at 3 engines). That implies the router’s practical value is cost-aware near-TrOCR quality, not beating TrOCR absolute accuracy, and that naive fusion of all engines is actively harmful on this handwriting+degradation mix. Caveats include hardware-dependent timings across re-runs, and the fact that the router still trails TrOCR by a small CER gap—so any claim of “better OCR” must be framed as efficiency, not supremacy.

---

## Figure 11: Fusion evaluation by fuse mode

This grouped comparison shows mean CER for fused output, the higher-confidence single-engine baseline, and the best-actual engine ceiling, split by fusion mode (`confidence_fallback` versus `token_fuse`) on predicted close-call rows. Categories on the x-axis are modes; series encode fused / single / best-actual CER. The pattern is that fused CER essentially matches the confidence-alone baseline under the similarity guard, while `token_fuse` cells are rare and often associated with already-empty OCR outputs rather than successful token mixing. That implies fusion is a safety mechanism more than an accuracy booster: dissimilar engine texts fall back to the better confidence score instead of producing hybrid garbage. Limitations: the eval is restricted to close-call subsets (not the full 720), and earlier debugging showed many `token_fuse` CER=1.0 cases were empty-on-both-engines contamination rather than fusion destroying good text.

---

## Figure 12: Residual plots — predicted vs actual CER

This three-panel scatter shows predicted CER (y) against actual CER (x) for Tesseract, Paddle, and TrOCR under the balanced MultiOutput RandomForest, each with a red dashed y=x reference line. Points near the diagonal indicate calibrated ranking-relevant predictions; a flat horizontal band would indicate collapse to predicting the mean. Empirically all three panels are healthy rather than collapsed: correlations are about 0.57 / 0.55 / 0.75 and predicted variance tracks actual variance, with TrOCR the tightest fit and lowest MAE. That implies the router is learning genuine image-conditioned CER structure—especially for TrOCR—rather than failing check #1/#4 from the project brief. Caveats: residuals diagnose regression quality, not whether argmin(predicted) always equals argmin(actual); minority mis-rankings can persist even with decent scatter; and high-CER tails remain noisy for Tesseract/Paddle.

---

## Figure 13: Engine-choice confusion matrix

This heatmap counts true best engine (rows; argmin actual CER) against predicted best engine (columns; argmin predicted CER) for the balanced router on the custom test set, with overall ranking accuracy annotated (~93.47%). Cell values are absolute counts; darker blues are larger. The dominant cell is true-TrOCR / pred-TrOCR (hundreds of cases), with smaller off-diagonals where the router recovers tesseract/paddle winners or falsely diverts TrOCR winners. That visualizes the class imbalance that shapes every other metric: headline accuracy is mostly “predict TrOCR,” while the scientifically interesting mass is the thin minority band. Limitations: ranking confusion is not CER-weighted (a miss on a near-tie costs little CER; a miss on a large gap costs more), and the matrix does not show dual-engine close-call fusion behavior.

---

## Figure 14: SHAP summary — Tesseract CER

This SHAP beeswarm explains the Tesseract RandomForest head on the custom test set. Features are ranked on the y-axis by mean absolute SHAP; the x-axis is SHAP value (positive = higher predicted CER); point color encodes the feature value (red high, blue low). Globally, **noise** ranks first, then **illumination**, then **blur**, with stroke_density, contrast, and skew trailing. Noise and blur show relatively clean monotonic color gradients: high values (red) push SHAP positive (worse predicted Tesseract CER). Illumination is high-impact but more scattered/non-monotonic, with low-illumination points spanning both large positive and negative SHAP. Compared with Figure 2’s severity sweep—which isolates extreme blur/lighting as TrOCR killers—this plot says that, for predicting *Tesseract* CER across the population, noise and illumination dominate more than skew. That is not a contradiction: Figure 2 measures TrOCR’s CER under one controlled degradation at a time, whereas SHAP here attributes the router’s Tesseract-CER predictions under co-occurring natural feature variation. A caveat is that SHAP explains the model, not ground-truth physics, and feature scales (e.g. blur magnitude) are pipeline-specific.

---

## Figure 15: SHAP summary — Paddle CER

This beeswarm is the same layout for the Paddle estimator. Rank order by mean |SHAP| is **noise**, **contrast**, **illumination**, then stroke_density, skew, and blur. Contrast and illumination show comparatively clean monotonic color structure (e.g. high contrast associated with higher predicted Paddle CER; illumination directionality is readable left-to-right). Noise, despite ranking first by magnitude, looks more scattered/non-monotonic in the beeswarm, with long tails that suggest interactions rather than a single slope. Relative to Figure 2, blur is *not* Paddle’s top global driver even though severe blur wrecks many OCR outputs in isolation; population-level importance instead emphasizes noise/contrast/illumination mixtures. Again, severity sweeps answer “what happens if we only intensify blur,” while SHAP answers “which features the Paddle CER head actually uses across the test mixture.” Interpret cautiously: high contrast may proxy other degradations, and Paddle’s absolute CER remains high on this handwriting set regardless of ranking.

---

## Figure 16: SHAP summary — TrOCR CER

This beeswarm explains the TrOCR CER head—the most consequential estimator for routing because TrOCR wins most lines. Features rank **stroke_density**, **contrast**, **noise**, **illumination**, then **blur**, then **skew**. Stroke_density, noise, and illumination show fairly clean monotonic red-right / blue-left structure (higher feature values → higher predicted TrOCR CER), while contrast has strong magnitude but notable extreme outliers. Critically, **blur ranks near the bottom globally**, which appears to disagree with Figure 2, where severe blur sharply raises TrOCR CER. This is not a contradiction: Figure 2’s blur curve isolates extreme synthetic blur; SHAP averages importance over a test distribution where many failures are better statistically tagged by stroke_density, contrast, and noise, and where blur often co-occurs with those signals. The router can still react correctly on blur-heavy minority rows (Figure 19) even if blur is not the strongest *average* attribution. Caveat: mean |SHAP| can understate rare but decisive features; dependence plots (Figures 17–18) are needed to see functional form.

---

## Figure 17: SHAP dependence — TrOCR CER vs stroke_density

This dependence plot puts `stroke_density` on the x-axis and the SHAP value for stroke_density on the y-axis (positive = raises predicted TrOCR CER), with point color showing an interaction feature (illumination). The key pattern is a nonlinear threshold: low stroke_density yields negative SHAP (helping TrOCR), while values above roughly ~0.2 climb into positive SHAP, especially alongside high illumination. That implies the balanced router treats “heavy/dense ink under bright illumination” as a TrOCR risk regime—consistent with stroke_density topping Figure 16. Versus Figure 2, stroke_density is not itself a named severity axis, so agreement is conceptual rather than one-to-one: population geometry/texture features can dominate controlled blur/lighting knobs when predicting TrOCR CER in mixture. Limitation: a small high-density cluster near 0.8–1.0 may be sparse; dependence colorings show correlation structure, not proven causal interactions.

---

## Figure 18: SHAP dependence — TrOCR CER vs blur

This dependence plot shows blur feature value versus SHAP contribution to predicted TrOCR CER, colored by an interacting feature (stroke_density). Unlike a clean severity ramp, the relationship is **scattered and non-monotonic**: many points sit at discrete blur levels (a signature of synthetic augmentation), and at near-zero blur the vertical SHAP spread is large, modulated by stroke_density. High blur clusters do not dominate with uniformly large positive SHAP the way Figure 2’s severe-blur TrOCR CER curve might suggest. That disagreement is expected and instructive: Figure 2 reports actual TrOCR CER when blur is intensified alone; Figure 18 reports how much the *model* attributes to the blur coordinate after other features already explain variance. Synthetic discreteness and feature collinearity mean blur’s marginal SHAP is weak even when blur degradations matter physically. Use this figure to caution readers against equating “blur hurts TrOCR in sweeps” with “blur is the top SHAP feature in the fitted router.”

---

## Figure 19: SHAP case study — correct minority (tesseract) prediction

This waterfall explains one correctly routed minority test image (`train_0122_blur_severe.png`), where true best and predicted best are both Tesseract. The plot starts from the expected Tesseract CER baseline \(E[f(X)]\) (~0.75) and adds feature contributions to reach \(f(x)\) (~0.87); red bars raise predicted CER, blue bars lower it. Locally, noise, stroke_density, and contrast push Tesseract CER up, while illumination and the recorded blur value contribute small downward adjustments—so the explanation is not simply “blur is high, therefore Tesseract.” The deeper implication is ranking, not absolute optimism: predicted Tesseract CER (~0.87) is still lower than predicted Paddle/TrOCR (~1.00), matching actual CERs where Tesseract wins despite being poor in absolute terms. Caveats: this is a single example; the waterfall explains `CER_tesseract` alone, not an explicit pairwise margin; and the filename label “blur/severe” can disagree with which feature SHAP credits most on that row—another instance of severity-tag versus attribution mismatch discussed for Figures 16–18.

---

## Appendix A1: degradation_debug_train_0080.png

This debug panel shows IAM line `train_0080` under the degradation tooling, typically with the original crop and one or more transformed views. It is a qualitative Methods check that the pipeline loads the line and applies transforms without cropping away the ink. No population trend should be inferred from a single ID. Treat it as appendix evidence of implementation correctness, not as a statistical result; individual lines can look atypical relative to mean CERs.

---

## Appendix A2: degradation_debug_train_0080_blur_sweep.png

This panel sweeps blur severity for `train_0080` from milder to stronger settings so the eye can see progressive softening of strokes. The pattern matches the intent of Figure 2’s blur axis, but for one exemplar only. It supports the claim that “severe blur” is visually meaningful, while remaining silent on engine-specific CER. Do not generalize sweep spacing from a single line to the full dataset.

---

## Appendix A3: degradation_debug_train_0080_severe.png

This panel gathers severe-tier degradations for `train_0080` across types. It shows that severe settings are aggressive yet still text-shaped. Useful for Methods storytelling; limited by n=1 and by the absence of OCR overlays or CER annotations on the pixels themselves.

---

## Appendix A4: degradation_debug_train_0092.png

Debug overview for `train_0092`, analogous to A1. Confirms the augmenter behaves on a second handwriting style/line length. Same caveat: anecdotal, not a sample estimate.

---

## Appendix A5: degradation_debug_train_0092_blur_sweep.png

Blur severity sweep for `train_0092`. Reinforces that blur intensity is controllable and visually ordered. Interpretation should stay qualitative; different base lines can show different failure thresholds even at the same nominal severity label.

---

## Appendix A6: degradation_debug_train_0092_severe.png

Severe multi-type degradations for `train_0092`. Illustrates cross-type diversity (lighting versus noise versus geometry) on one source line. Not a substitute for the aggregated severity plot in Figure 2.

---

## Appendix A7: degradation_debug_train_0152.png

Debug overview for `train_0152`. Adds another handwriting exemplar to the QA set. No quantitative axes; appendix-only.

---

## Appendix A8: degradation_debug_train_0152_blur_sweep.png

Blur sweep for `train_0152`. Same role as other blur sweeps: visual calibration of the blur operator. Subject to line-specific stroke thickness interacting with blur kernels.

---

## Appendix A9: degradation_debug_train_0152_severe.png

Severe degradations for `train_0152`. Helps readers see that “severe” is not a single look—lighting washout and blur soft-focus fail differently. Still n=1 per panel.

---

## Appendix A10: degradation_debug_train_0189.png

Debug overview for `train_0189`. Continues the multi-line QA series used while tuning augmentation strength. Not linked to router predictions.

---

## Appendix A11: degradation_debug_train_0189_blur_sweep.png

Blur sweep for `train_0189`. Useful if the paper needs an extra visual example of progressive blur; does not alter the statistical conclusions of Figures 2 or 18.

---

## Appendix A12: degradation_debug_train_0189_severe.png

Severe multi-degradation views for `train_0189`. Same appendix function as other severe grids. Avoid over-reading any single cell that looks unreadable: labeled CERs on the full set remain finite on average.

---

## Appendix A13: degradation_debug_train_0251.png

Debug overview for `train_0251`. Completes the set of hand-picked QA lines. No ranking or SHAP content.

---

## Appendix A14: degradation_debug_train_0251_blur_sweep.png

Blur sweep for `train_0251`. Note that some lines are shorter or lighter-inked, so identical blur parameters can look milder or harsher; that visual variability is itself a caveat when equating filename severity with feature magnitude.

---

## Appendix A15: degradation_debug_train_0251_severe.png

Severe degradations for `train_0251`. Final appendix exemplar for augmentation QA. Suitable for Methods supplements; not for estimating router accuracy, fusion behavior, or SHAP rankings.

---

## Cross-cutting note on SHAP vs severity sweeps

Figures 2 and 14–18 answer different questions. Figure 2 reports how **actual TrOCR CER** moves when a **single** degradation type is intensified. Figures 14–18 report how the **fitted multi-output RF** attributes **predicted CER** to OpenCV features across a **mixed** test population. Agreement (e.g. illumination/noise mattering for classical engines; blur hurting TrOCR in sweeps) supports physical plausibility. Disagreement (especially TrOCR’s low global SHAP rank for blur versus Figure 2’s severe-blur spike) is expected when features collinearly encode failures, when synthetic blur occupies discrete levels, and when stroke_density/contrast already absorb much of the predictable variance. Neither view alone is the full story; together they motivate both controlled ablations and population-level explanations in the discussion.
