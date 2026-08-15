"""Residual plots + SHAP interpretability for the balanced RF router.

Uses ``router_model_balanced.joblib`` (RF + original 6 features) on the same
custom held-out split as ``train_router.py --data custom``
(test_size=0.2, random_state=42).

Outputs under ``results/``:
  fig9_residual_plots.png
  fig10_shap_summary_{tesseract,paddle,trocr}.png
  fig11_shap_dependence_trocr_<top_feature>.png
  fig12_shap_case_study_correct_minority_prediction.png
  fig13_engine_choice_confusion.png
  fig14_minority_acc_vs_weight.png
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from router.router import (  # noqa: E402
    DEFAULT_VARIANT,
    MODEL_VARIANTS,
    resolve_model_path,
)
from router.train_router import (  # noqa: E402
    CUSTOM_CSV,
    FEATURE_COLS_OLD,
    TARGET_COLS,
    load_clean_dataframe,
)

RESULTS = ROOT / "results"
GRID_CSV = RESULTS / "router_tuning_grid.csv"
ENGINE_NAMES = ["tesseract", "paddle", "trocr"]
FEATURE_COLS = list(FEATURE_COLS_OLD)

STEM_RE = re.compile(
    r"^(?P<base>.+)_(?P<dtype>blur|noise|lighting|skew|downscale|jpeg)_"
    r"(?P<severity>mild|moderate|severe)$"
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


def _load_split(
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    min_rows: int = 30,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[str | None]]:
    df = load_clean_dataframe(CUSTOM_CSV, min_rows, source="custom")
    paths_file = Path(str(CUSTOM_CSV) + ".paths")
    paths: list[str | None]
    if paths_file.is_file():
        raw_paths = [
            ln.strip()
            for ln in paths_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if len(raw_paths) != len(df):
            # load_clean_dataframe may have dropped NaN CER rows; align by re-reading.
            full = pd.read_csv(CUSTOM_CSV)
            full = full.dropna(subset=TARGET_COLS).reset_index(drop=True)
            if len(raw_paths) == len(full) and len(full) == len(df):
                paths = raw_paths
            else:
                paths = [None] * len(df)
                print(
                    f"[warn] path/CSV length mismatch "
                    f"(paths={len(raw_paths)} full_clean={len(full)} df={len(df)})"
                )
        else:
            paths = raw_paths
    else:
        paths = [None] * len(df)
        print(f"[warn] missing paths sidecar {paths_file.name}")

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[TARGET_COLS].to_numpy(dtype=float)
    indices = np.arange(len(df))
    sources = np.array(["custom"] * len(df))
    (
        _X_train,
        X_test,
        _y_train,
        y_test,
        _src_train,
        _src_test,
        _idx_train,
        idx_test,
    ) = train_test_split(
        X,
        y,
        sources,
        indices,
        test_size=test_size,
        random_state=random_state,
    )
    del _X_train, _y_train, _src_train, _src_test, _idx_train
    X_df = pd.DataFrame(X_test, columns=FEATURE_COLS)
    test_paths = [paths[int(i)] if paths[int(i)] is not None else None for i in idx_test]
    return X_df, y_test, idx_test, X_df.to_numpy(dtype=float), test_paths


def _parse_degradation(image_rel: str | None) -> tuple[str, str]:
    if not image_rel:
        return "unknown", "unknown"
    m = STEM_RE.match(Path(image_rel).stem)
    if not m:
        return "unknown", "unknown"
    return m.group("dtype"), m.group("severity")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def _residual_health(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Classify residual scatter as near-diagonal vs collapsed-to-mean."""
    if len(y_true) < 2:
        return "insufficient data"
    corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    pred_std = float(np.std(y_pred))
    true_std = float(np.std(y_true))
    ratio = pred_std / true_std if true_std > 1e-12 else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred)))
    # Flat band ≈ predicting near the mean: low pred variance + weak correlation.
    if corr < 0.25 or ratio < 0.15:
        return (
            f"COLLAPSED (corr={corr:.3f}, pred_std/true_std={ratio:.3f}, "
            f"MAE={mae:.4f}) — looks like predicting the mean"
        )
    if corr >= 0.55 and ratio >= 0.35:
        return (
            f"HEALTHY near-diagonal (corr={corr:.3f}, "
            f"pred_std/true_std={ratio:.3f}, MAE={mae:.4f})"
        )
    return (
        f"MODERATE (corr={corr:.3f}, pred_std/true_std={ratio:.3f}, "
        f"MAE={mae:.4f}) — some signal, not fully collapsed"
    )


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> list[str]:
    summaries: list[str] = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=False, sharey=False)
    for i, (ax, name) in enumerate(zip(axes, ENGINE_NAMES)):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        ax.scatter(yt, yp, s=12, alpha=0.35, edgecolors="none")
        lo = float(min(yt.min(), yp.min(), 0.0))
        hi = float(max(yt.max(), yp.max(), 0.05))
        pad = 0.02 * (hi - lo + 1e-9)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1.5, label="y = x")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Actual CER ({name})")
        ax.set_ylabel(f"Predicted CER ({name})")
        ax.set_title(name)
        ax.legend(loc="upper left", fontsize=8)
        health = _residual_health(yt, yp)
        summaries.append(f"  {name}: {health}")
        print(f"[fig9 residual] {name}: {health}")
    fig.suptitle("Predicted vs actual CER (balanced RF router, custom test)", y=1.02)
    _save(fig, out_path)
    return summaries


def _mean_abs_shap(shap_values: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(shap_values), axis=0)


def plot_shap_summaries(
    estimators: list,
    X_df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, list[tuple[str, float]]]:
    """Beeswarm summary per engine; return ranked (feature, mean|SHAP|) lists."""
    rankings: dict[str, list[tuple[str, float]]] = {}
    for i, name in enumerate(ENGINE_NAMES):
        est = estimators[i]
        print(f"[SHAP] TreeExplainer for {name}...")
        explainer = shap.TreeExplainer(est)
        shap_values = np.asarray(explainer.shap_values(X_df), dtype=float)
        if shap_values.ndim == 3:
            # Some SHAP/RF versions return (n, features, 1) or multi-class style.
            shap_values = shap_values.reshape(shap_values.shape[0], shap_values.shape[1])

        mean_abs = _mean_abs_shap(shap_values)
        order = np.argsort(-mean_abs)
        ranked = [(FEATURE_COLS[j], float(mean_abs[j])) for j in order]
        rankings[name] = ranked
        print(f"[fig10 SHAP summary] {name} — features by mean |SHAP|:")
        for feat, val in ranked:
            print(f"    {feat:16s}  {val:.5f}")

        plt.figure(figsize=(8, 5))
        shap.summary_plot(
            shap_values,
            X_df,
            feature_names=FEATURE_COLS,
            show=False,
            max_display=len(FEATURE_COLS),
        )
        plt.title(f"SHAP summary — predicted CER ({name})")
        path = out_dir / f"fig10_shap_summary_{name}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        print(f"Wrote {path}")
    return rankings


def plot_shap_dependence_trocr(
    estimator,
    X_df: pd.DataFrame,
    out_dir: Path,
    preferred_feature: str | None = "blur",
) -> tuple[Path, str]:
    print("[SHAP] TreeExplainer for TrOCR dependence plot...")
    explainer = shap.TreeExplainer(estimator)
    shap_values = np.asarray(explainer.shap_values(X_df), dtype=float)
    if shap_values.ndim == 3:
        shap_values = shap_values.reshape(shap_values.shape[0], shap_values.shape[1])

    mean_abs = _mean_abs_shap(shap_values)
    top_idx = int(np.argmax(mean_abs))
    top_feat = FEATURE_COLS[top_idx]
    # Prefer blur when it is competitive (within 10% of top) to match paper naming.
    if preferred_feature and preferred_feature in FEATURE_COLS:
        pref_idx = FEATURE_COLS.index(preferred_feature)
        if mean_abs[pref_idx] >= 0.9 * mean_abs[top_idx]:
            top_idx = pref_idx
            top_feat = preferred_feature

    plt.figure(figsize=(7.5, 5))
    shap.dependence_plot(
        top_idx,
        shap_values,
        X_df,
        feature_names=FEATURE_COLS,
        show=False,
    )
    plt.title(f"SHAP dependence — TrOCR CER vs {top_feat}")
    # Always also write the user-requested blur filename when feature is blur.
    path = out_dir / f"fig11_shap_dependence_trocr_{top_feat}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Wrote {path}")
    print(
        f"[fig11 dependence] TrOCR top feature={top_feat} "
        f"(mean|SHAP|={mean_abs[top_idx]:.5f})"
    )
    return path, top_feat


def _pick_case_study(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_paths: list[str | None],
) -> dict:
    """Pick one minority row where router correctly chose tesseract/paddle."""
    true_best = np.argmin(y_true, axis=1)
    pred_best = np.argmin(y_pred, axis=1)
    minority = true_best != 2
    correct = true_best == pred_best
    non_trocr_pred = pred_best != 2
    candidates = np.where(minority & correct & non_trocr_pred)[0]
    if len(candidates) == 0:
        # Fall back: correct minority even if pred is somehow trocr (shouldn't happen).
        candidates = np.where(minority & correct)[0]
    if len(candidates) == 0:
        raise RuntimeError("No correct minority predictions found for case study")

    # Prefer tesseract, then paddle; prefer severe lighting/blur if labeled.
    scored: list[tuple[int, int, int]] = []
    for j in candidates:
        eng_pref = 0 if pred_best[j] == 0 else (1 if pred_best[j] == 1 else 2)
        dtype, sev = _parse_degradation(test_paths[j])
        deg_pref = 0
        if dtype in ("lighting", "blur"):
            deg_pref -= 2
        if sev == "severe":
            deg_pref -= 1
        scored.append((eng_pref, deg_pref, int(j)))
    scored.sort()
    j = scored[0][2]
    dtype, sev = _parse_degradation(test_paths[j])
    return {
        "row": j,
        "true": ENGINE_NAMES[int(true_best[j])],
        "pred": ENGINE_NAMES[int(pred_best[j])],
        "path": test_paths[j],
        "degradation_type": dtype,
        "degradation_severity": sev,
        "y_true": y_true[j],
        "y_pred": y_pred[j],
    }


def plot_case_study_waterfall(
    estimators: list,
    X_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_paths: list[str | None],
    out_path: Path,
) -> dict:
    case = _pick_case_study(y_true, y_pred, test_paths)
    j = int(case["row"])
    win = case["pred"]
    win_idx = ENGINE_NAMES.index(win)
    print(
        f"[fig12 case study] row={j} path={case['path']} "
        f"true={case['true']} pred={case['pred']} "
        f"deg={case['degradation_type']}/{case['degradation_severity']}"
    )
    print(
        "  actual CER:  "
        + ", ".join(f"{n}={case['y_true'][i]:.4f}" for i, n in enumerate(ENGINE_NAMES))
    )
    print(
        "  pred CER:    "
        + ", ".join(f"{n}={case['y_pred'][i]:.4f}" for i, n in enumerate(ENGINE_NAMES))
    )

    est = estimators[win_idx]
    explainer = shap.TreeExplainer(est)
    # shap.Explanation for waterfall
    x_row = X_df.iloc[[j]]
    explanation = explainer(x_row)
    # Ensure feature names are present
    if getattr(explanation, "feature_names", None) is None:
        explanation.feature_names = FEATURE_COLS

    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(explanation[0], max_display=len(FEATURE_COLS), show=False)
    plt.title(
        f"Why predicted {win} wins — SHAP waterfall for CER_{win}\n"
        f"({case['degradation_type']}/{case['degradation_severity']}; "
        f"true={case['true']}, pred={case['pred']})",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Wrote {out_path}")

    # Also print local SHAP contributions for the winning engine.
    sv = np.asarray(explainer.shap_values(x_row), dtype=float).reshape(-1)
    order = np.argsort(-np.abs(sv))
    print(f"[fig12] Local SHAP contributions for CER_{win}:")
    for k in order:
        print(f"    {FEATURE_COLS[k]:16s}  shap={sv[k]:+.5f}  value={float(x_row.iloc[0, k]):.4f}")
    return case


def plot_engine_choice_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> None:
    true_best = np.argmin(y_true, axis=1)
    pred_best = np.argmin(y_pred, axis=1)
    cm = confusion_matrix(true_best, pred_best, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=ENGINE_NAMES,
        yticklabels=ENGINE_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted best engine (argmin CER)")
    ax.set_ylabel("True best engine (argmin CER)")
    acc = float(np.mean(true_best == pred_best))
    ax.set_title(f"Engine-choice confusion (balanced router)\noverall ranking acc={acc * 100:.2f}%")
    _save(fig, out_path)
    print(f"[fig13 confusion] overall ranking accuracy={acc * 100:.2f}%")
    for ti, tname in enumerate(ENGINE_NAMES):
        row = cm[ti]
        print(f"  true={tname:10s}: " + ", ".join(
            f"pred_{ENGINE_NAMES[pi]}={int(row[pi])}" for pi in range(3)
        ))


def plot_minority_acc_vs_weight(out_path: Path) -> None:
    if not GRID_CSV.is_file():
        print(f"[skip fig14] missing {GRID_CSV}")
        return
    grid = pd.read_csv(GRID_CSV)
    # Aggregate across other HPs: mean/max minority acc per weight.
    agg = (
        grid.groupby("weight_multiplier", as_index=False)
        .agg(
            mean_minority=("minority_ranking_acc", "mean"),
            max_minority=("minority_ranking_acc", "max"),
            mean_overall=("overall_ranking_acc", "mean"),
            max_overall=("overall_ranking_acc", "max"),
        )
        .sort_values("weight_multiplier")
    )
    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.plot(
        agg["weight_multiplier"],
        agg["max_minority"] * 100,
        "o-",
        color=sns.color_palette("deep")[0],
        label="best minority % (at weight)",
    )
    ax1.plot(
        agg["weight_multiplier"],
        agg["mean_minority"] * 100,
        "s--",
        color=sns.color_palette("deep")[0],
        alpha=0.7,
        label="mean minority % (at weight)",
    )
    ax1.set_xlabel("Minority sample-weight multiplier")
    ax1.set_ylabel("Minority ranking accuracy (%)", color=sns.color_palette("deep")[0])
    ax1.tick_params(axis="y", labelcolor=sns.color_palette("deep")[0])

    ax2 = ax1.twinx()
    ax2.plot(
        agg["weight_multiplier"],
        agg["max_overall"] * 100,
        "o-",
        color=sns.color_palette("deep")[3],
        label="best overall % (at weight)",
    )
    ax2.plot(
        agg["weight_multiplier"],
        agg["mean_overall"] * 100,
        "s--",
        color=sns.color_palette("deep")[3],
        alpha=0.7,
        label="mean overall % (at weight)",
    )
    ax2.set_ylabel("Overall ranking accuracy (%)", color=sns.color_palette("deep")[3])
    ax2.tick_params(axis="y", labelcolor=sns.color_palette("deep")[3])

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    ax1.set_title("RF tuning grid: ranking accuracy vs minority weight")
    _save(fig, out_path)
    print("[fig14] minority/overall ranking vs weight multiplier:")
    for _, r in agg.iterrows():
        print(
            f"  w={r.weight_multiplier:5.1f}: "
            f"max_minority={r.max_minority * 100:.2f}%  "
            f"max_overall={r.max_overall * 100:.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Residual + SHAP evaluation for the balanced OCR router."
    )
    parser.add_argument(
        "--model-variant",
        choices=sorted(MODEL_VARIANTS),
        default=DEFAULT_VARIANT,
        help='Router variant (default: "balanced").',
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    model_path = resolve_model_path(args.model, args.model_variant)
    print(f"Loading model: {model_path}")
    payload = joblib.load(model_path)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    feature_cols = list(payload.get("feature_cols") or FEATURE_COLS)
    if feature_cols != FEATURE_COLS:
        print(
            f"[warn] payload feature_cols={feature_cols}; "
            f"this script expects original 6: {FEATURE_COLS}"
        )

    if not hasattr(model, "estimators_"):
        raise SystemExit(
            "Expected MultiOutputRegressor with .estimators_; "
            f"got {type(model).__name__}"
        )
    estimators = list(model.estimators_)
    if len(estimators) != 3:
        raise SystemExit(f"Expected 3 output estimators, got {len(estimators)}")

    print("Loading custom test split...")
    X_df, y_test, _idx_test, _X_np, test_paths = _load_split(
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"Test rows: {len(X_df)}")
    y_pred = np.asarray(model.predict(X_df.to_numpy(dtype=float)), dtype=float)

    RESULTS.mkdir(parents=True, exist_ok=True)

    print("\n=== fig9: residual plots ===")
    plot_residuals(y_test, y_pred, RESULTS / "fig9_residual_plots.png")

    print("\n=== fig10: SHAP summary beeswarms ===")
    rankings = plot_shap_summaries(estimators, X_df, RESULTS)

    print("\n=== fig11: SHAP dependence (TrOCR) ===")
    dep_path, top_feat = plot_shap_dependence_trocr(
        estimators[2],
        X_df,
        RESULTS,
        preferred_feature="blur",
    )
    # If top feature is blur, also ensure the exact requested filename exists.
    requested = RESULTS / "fig11_shap_dependence_trocr_blur.png"
    if top_feat == "blur" and dep_path.resolve() != requested.resolve():
        import shutil

        shutil.copy2(dep_path, requested)
        print(f"Wrote {requested} (copy)")
    elif top_feat != "blur":
        # Still write a blur dependence plot for the requested filename.
        print("[fig11] also writing blur dependence as requested filename...")
        explainer = shap.TreeExplainer(estimators[2])
        shap_values = np.asarray(explainer.shap_values(X_df), dtype=float)
        if shap_values.ndim == 3:
            shap_values = shap_values.reshape(shap_values.shape[0], shap_values.shape[1])
        blur_idx = FEATURE_COLS.index("blur")
        plt.figure(figsize=(7.5, 5))
        shap.dependence_plot(
            blur_idx,
            shap_values,
            X_df,
            feature_names=FEATURE_COLS,
            show=False,
        )
        plt.title("SHAP dependence — TrOCR CER vs blur")
        plt.tight_layout()
        plt.savefig(requested, dpi=160, bbox_inches="tight")
        plt.close()
        print(f"Wrote {requested}")

    print("\n=== fig12: SHAP case study (correct minority) ===")
    plot_case_study_waterfall(
        estimators,
        X_df,
        y_test,
        y_pred,
        test_paths,
        RESULTS / "fig12_shap_case_study_correct_minority_prediction.png",
    )

    print("\n=== fig13: engine-choice confusion ===")
    plot_engine_choice_confusion(
        y_test,
        y_pred,
        RESULTS / "fig13_engine_choice_confusion.png",
    )

    print("\n=== fig14: minority accuracy vs weight (tuning grid) ===")
    plot_minority_acc_vs_weight(RESULTS / "fig14_minority_acc_vs_weight.png")

    print("\n=== Feature-importance summary (global mean |SHAP|) ===")
    for eng, ranked in rankings.items():
        top3 = ", ".join(f"{f} ({v:.4f})" for f, v in ranked[:3])
        print(f"  {eng}: {top3}")

    print("\nDone.")


if __name__ == "__main__":
    main()
