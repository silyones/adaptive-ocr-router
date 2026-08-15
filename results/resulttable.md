# Results tables

Clean markdown tables pulled from saved CSVs / joblib metrics under `results/` and `router/`.  
All values are from on-disk artifacts (not approximated). Missing metrics are marked **—**.

Sources are noted under each table.

---

## Table 1: Engine baselines — clean IAM vs custom degraded

Mean CER, exact-match rate (CER = 0), and lowest-CER share (fraction of rows where that engine has the minimum CER among the three). WER is not stored in the training CSVs.

**Source:** `router/router_training_data.csv` (n = 10373 clean rows); `router/router_training_data_custom.csv` (n = 3600).

| Corpus | Engine | n | Mean CER | Exact match (%) | Lowest-CER share (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean IAM | Tesseract | 10373 | 0.6032 | 0.01 | 0.14 |
| Clean IAM | Paddle | 10373 | 0.6890 | 0.01 | 0.04 |
| Clean IAM | TrOCR | 10373 | 0.0234 | 73.51 | 99.82 |
| Custom degraded | Tesseract | 3600 | 0.7862 | 0.00 | 3.86 |
| Custom degraded | Paddle | 3600 | 0.7456 | 0.00 | 1.58 |
| Custom degraded | TrOCR | 3600 | 0.1263 | 57.56 | 94.56 |

---

## Table 2: Degradation severity sweep — TrOCR mean CER

TrOCR mean CER on the matched IAM originals for the 300 source lines used per degradation type, and on the custom moderate / severe variants of those lines (300 images per cell).

**Source:** `router/router_training_data_custom.csv` + `.paths`; originals from `router/router_training_data.csv` + `.paths` joined on IAM stem.

| Degradation type | Original n | Original CER | Moderate n | Moderate CER | Severe n | Severe CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| blur | 300 | 0.0123 | 300 | 0.1250 | 300 | 0.5505 |
| noise | 300 | 0.0123 | 300 | 0.0321 | 300 | 0.0744 |
| lighting | 300 | 0.0123 | 300 | 0.0357 | 300 | 0.3670 |
| skew | 300 | 0.0123 | 300 | 0.0292 | 300 | 0.1354 |
| downscale | 300 | 0.0123 | 300 | 0.0156 | 300 | 0.1280 |
| jpeg | 300 | 0.0123 | 300 | 0.0127 | 300 | 0.0107 |

---

## Table 2b: Severity sweep — all engines (moderate / severe)

Mean CER per engine on the same custom cells as Table 2 (n = 300 each).

**Source:** `router/router_training_data_custom.csv` + `.paths`.

| Degradation | Severity | CER Tesseract | CER Paddle | CER TrOCR |
| --- | --- | ---: | ---: | ---: |
| blur | moderate | 0.6892 | 0.6212 | 0.1250 |
| blur | severe | 0.8345 | 0.8495 | 0.5505 |
| noise | moderate | 0.9896 | 0.7945 | 0.0321 |
| noise | severe | 0.9997 | 0.9420 | 0.0744 |
| lighting | moderate | 0.7011 | 0.6812 | 0.0357 |
| lighting | severe | 0.7001 | 0.7733 | 0.3670 |
| skew | moderate | 0.8641 | 0.6791 | 0.0292 |
| skew | severe | 0.9171 | 0.7376 | 0.1354 |
| downscale | moderate | 0.6662 | 0.6613 | 0.0156 |
| downscale | severe | 0.7101 | 0.7268 | 0.1280 |
| jpeg | moderate | 0.6875 | 0.7210 | 0.0127 |
| jpeg | severe | 0.6747 | 0.7595 | 0.0107 |

---

## Table 3: Router ranking — real RF vs Dummy vs always-TrOCR

Ranking accuracy = fraction of test rows where `argmin(predicted CER)` equals `argmin(actual CER)`. Minority = rows where the true best engine is not TrOCR (n = 43 / 720 on this split).

**Source:** `router/router_model_custom.joblib` (unweighted); `router/router_model_custom_weighted.joblib` / `router_model_balanced.joblib` (sample-weighted); DummyRegressor(mean) and Trivial-always-TrOCR recomputed on the same custom split (`test_size=0.2`, `random_state=42`).

| Model | Training | Overall ranking (%) | Minority ranking (%) | n minority |
| --- | --- | ---: | ---: | ---: |
| Real RF (old-6) | Unweighted | 94.17 | 23.26 | 43 |
| DummyRegressor (mean) | — (fit on train) | 94.03 | 0.00 | 43 |
| Trivial always-TrOCR | — | 94.03 | 0.00 | 43 |
| Real RF (old-6) | Sample-weighted (≈18.8×) | 93.47 | 34.88 | 43 |
| DummyRegressor (mean) | — (same test baseline) | 94.03 | 0.00 | 43 |
| Trivial always-TrOCR | — | 94.03 | 0.00 | 43 |

Test-set TrOCR-win rate (true best = TrOCR): **94.03%** (677 / 720).

---

## Table 4: RF vs XGBoost × old-6 vs new-10 features

Sample-weighted custom training; same holdout split. Winner on minority ranking: **RF + old 6**.

**Source:** `results/model_feature_comparison.csv`.

| Model | Feature set | n features | Overall ranking (%) | Minority ranking (%) | Tess MAE | Paddle MAE | TrOCR MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF | old | 6 | 93.47 | **34.88** | 0.1436 | 0.1377 | 0.0868 |
| RF | new | 10 | 93.89 | 27.91 | 0.1336 | 0.1288 | 0.0736 |
| XGB | old | 6 | 93.89 | 25.58 | 0.1557 | 0.1417 | 0.0851 |
| XGB | new | 10 | 93.19 | 20.93 | 0.1384 | 0.1287 | 0.0720 |

---

## Table 5: RF hyperparameter tuning — balanced vs minority_optimized (and top grid rows)

**Named variants** used in the paper:

| Variant | n_estimators | max_depth | min_samples_leaf | Weight | Overall ranking (%) | Minority ranking (%) | Source |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **balanced** (default) | 200 | None | 1 | ≈18.8 (`1/frac`) | **93.47** | 34.88 | `router_model_balanced.joblib` / `model_feature_comparison.csv` |
| **minority_optimized** | 100 | 10 | 5 | 40 | 89.72 | **44.19** | `router_tuning_grid.csv` row 1; `router_model_minority_optimized.joblib` |

**Top-5 grid configs by minority ranking** (`results/router_tuning_grid.csv`; `max_depth=-1` means unlimited):

| Rank | n_est | depth | leaf | weight | Minority (%) | Overall (%) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 100 | 10 | 5 | 40 | 44.19 | 89.72 |
| 2 | 400 | 20 | 5 | 40 | 44.19 | 89.72 |
| 3 | 200 | 10 | 5 | 40 | 44.19 | 89.44 |
| 4 | 400 | 10 | 5 | 40 | 44.19 | 89.44 |
| 5 | 100 | 10 | 3 | 40 | 41.86 | 90.00 |

Closest grid row to the balanced recipe (`n=200`, depth=None, leaf=1, w=18.8): overall **93.33%**, minority **34.88%** (fixed multiplier 18.8 vs exact `1/frac` in `train_router.py`).

---

## Table 6: Main comparison (Section 13) — custom held-out test, n = 720

Same OCR pass for both router variants (`--both-variants`). Baseline engine rows are identical across the two summary CSVs.

**Source:** `results/final_comparison_balanced.csv`, `results/final_comparison_minority_optimized.csv` (detail: `final_comparison_detail_both.csv`).

| Method | CER | WER | Avg time (s) | Avg #engines |
| --- | ---: | ---: | ---: | ---: |
| Tesseract-only | 0.7955 | 1.0186 | 0.627 | 1.00 |
| Paddle-only | 0.7554 | 0.9564 | 1.857 | 1.00 |
| TrOCR-only | **0.1236** | **0.1932** | 1.220 | 1.00 |
| Run-all + majority-vote | 0.1985 | 0.2959 | 3.704 | 3.00 |
| Regression router (**balanced**) | 0.1273 | 0.2002 | 1.781 | **1.03** |
| Regression router (**minority_optimized**) | 0.1418 | 0.2205 | 1.685 | 1.07 |

---

## Table 7: Fusion evaluation — fused vs single vs best-actual ceiling

Evaluated on custom rows with predicted top-2 CER gap &lt; 0.05 (n = 102). Similarity guard threshold = 0.6 (token-level).

**Source:** `results/fusion_evaluation.csv`.

| Subset | n | Mean fused CER | Mean single (higher-conf) CER | Mean best-actual CER | Fusion beats single (%) | Fusion matches best-actual (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All close-calls | 102 | 0.7208 | 0.7208 | 0.6825 | 0.0 | 76.5 |
| `confidence_fallback` | 85 | 0.6649 | 0.6649 | 0.6345 | 0.0 | 75.3 |
| `token_fuse` | 17 | 1.0000 | 1.0000 | 0.9223 | 0.0 | 82.4 |

---

## Table 8: Minority-case routing by degradation type

Sample-weighted / balanced RF on the custom test minority rows (true best ≠ TrOCR; n = 43). Correct = predicted best engine equals true best.

**Source:** recomputed from `router/router_model_custom_weighted.joblib` + `router_training_data_custom.csv` + `.paths` (same procedure as `make_paper_plots.py` fig5 / `diagnose_minority_cases.py`).

| Degradation type | n minority | Correct | Incorrect | Correct (%) |
| --- | ---: | ---: | ---: | ---: |
| blur | 20 | 4 | 16 | 20.0 |
| lighting | 17 | 11 | 6 | 64.7 |
| skew | 4 | 0 | 4 | 0.0 |
| noise | 1 | 0 | 1 | 0.0 |
| downscale | 1 | 0 | 1 | 0.0 |
| jpeg | 0 | — | — | — |
| **Total** | **43** | **15** | **28** | **34.9** |

(15/43 = 34.88%, matching Table 3 sample-weighted minority ranking.)

---

## Notes on precision

- Ranking percentages are shown to two decimals from exact fractions in the joblibs/CSVs (e.g. 0.934722… → 93.47%).
- Table 1 / 2 CER values rounded to four decimals for readability; full floats live in the cited CSVs.
- Wall-clock times in Table 6 are machine- and load-dependent; CER/WER are the primary reproducible columns.
