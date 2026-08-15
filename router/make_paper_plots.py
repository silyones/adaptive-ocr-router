"""Generate paper figures from on-disk training CSVs and evaluation results.

Saves labeled PNGs under results/ and prints a caption manifest.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from router.train_router import (  # noqa: E402
    FEATURE_COLS_OLD,
    TARGET_COLS,
    load_clean_dataframe,
)

RESULTS = ROOT / "results"
IAM_CSV = ROOT / "router" / "router_training_data.csv"
CUSTOM_CSV = ROOT / "router" / "router_training_data_custom.csv"
CUSTOM_PATHS = Path(str(CUSTOM_CSV) + ".paths")
FINAL_CMP = RESULTS / "final_comparison.csv"
FUSION_EVAL = RESULTS / "fusion_evaluation.csv"
MODEL_CMP = RESULTS / "model_feature_comparison.csv"

STEM_RE = re.compile(
    r"^(?P<base>.+)_(?P<dtype>blur|noise|lighting|skew|downscale|jpeg)_"
    r"(?P<severity>mild|moderate|severe)$"
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def _save(fig: plt.Figure, name: str, caption: str, manifest: list[tuple[str, str]]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    manifest.append((path.name, caption))
    print(f"Wrote {path}")
    return path


def fig1_engine_cer_clean_vs_degraded(manifest: list[tuple[str, str]]) -> None:
    iam = load_clean_dataframe(IAM_CSV, min_rows=1, source="iam")
    custom = load_clean_dataframe(CUSTOM_CSV, min_rows=1, source="custom")
    engines = ["tesseract", "paddle", "trocr"]
    rows = []
    for eng in engines:
        col = f"CER_{eng}"
        rows.append({"engine": eng, "dataset": "Clean IAM", "mean_CER": float(iam[col].mean())})
        rows.append(
            {"engine": eng, "dataset": "Custom degraded", "mean_CER": float(custom[col].mean())}
        )
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=df, x="engine", y="mean_CER", hue="dataset", ax=ax)
    ax.set_title("Mean CER by OCR engine: clean IAM vs custom degraded")
    ax.set_xlabel("OCR engine")
    ax.set_ylabel("Mean Character Error Rate (CER)")
    ax.legend(title="Dataset")
    _save(
        fig,
        "fig1_engine_cer_clean_vs_degraded.png",
        "Mean CER for Tesseract, Paddle, and TrOCR on clean IAM handwriting lines versus the multi-severity custom degraded set.",
        manifest,
    )


def fig2_trocr_cer_vs_severity(manifest: list[tuple[str, str]]) -> None:
    """TrOCR CER vs severity from the custom labeled set (+ IAM originals)."""
    custom = pd.read_csv(CUSTOM_CSV)
    paths = [
        ln.strip()
        for ln in CUSTOM_PATHS.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    n = min(len(custom), len(paths))
    custom = custom.iloc[:n].copy()
    custom["image_rel"] = paths[:n]

    iam = load_clean_dataframe(IAM_CSV, min_rows=1)
    # Map IAM stem -> CER_trocr for "original" baseline per base line.
    iam_paths_file = Path(str(IAM_CSV) + ".paths")
    iam_orig: dict[str, float] = {}
    if iam_paths_file.is_file():
        ipaths = [
            ln.strip()
            for ln in iam_paths_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for i, rel in enumerate(ipaths[: len(iam)]):
            stem = Path(rel).stem
            iam_orig[stem] = float(iam.iloc[i]["CER_trocr"])
    global_orig = float(iam["CER_trocr"].mean())

    rows = []
    for dtype in ["blur", "lighting", "noise", "skew", "downscale", "jpeg"]:
        # original point: mean of matching IAM bases when available
        bases = []
        for rel in custom["image_rel"]:
            m = STEM_RE.match(Path(rel).stem)
            if m and m.group("dtype") == dtype:
                bases.append(m.group("base"))
        bases = sorted(set(bases))
        orig_vals = [iam_orig[b] for b in bases if b in iam_orig]
        orig_mean = float(np.mean(orig_vals)) if orig_vals else global_orig
        rows.append(
            {"degradation_type": dtype, "severity": "original", "mean_CER_trocr": orig_mean}
        )
        for sev in ("moderate", "severe"):
            mask = []
            for rel in custom["image_rel"]:
                m = STEM_RE.match(Path(rel).stem)
                mask.append(bool(m and m.group("dtype") == dtype and m.group("severity") == sev))
            sub = custom.loc[np.asarray(mask), "CER_trocr"]
            if len(sub) == 0:
                continue
            rows.append(
                {
                    "degradation_type": dtype,
                    "severity": sev,
                    "mean_CER_trocr": float(sub.mean()),
                }
            )

    df = pd.DataFrame(rows)
    order = ["original", "moderate", "severe"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for dtype, g in df.groupby("degradation_type"):
        g = g.set_index("severity").reindex(order)
        ax.plot(order, g["mean_CER_trocr"].to_numpy(), marker="o", label=dtype)
    ax.set_title("TrOCR mean CER vs degradation severity")
    ax.set_xlabel("Severity")
    ax.set_ylabel("Mean TrOCR CER")
    ax.legend(title="Degradation type", loc="best")
    _save(
        fig,
        "fig2_trocr_cer_vs_severity.png",
        "TrOCR mean CER across original, moderate, and severe settings for each degradation type on the custom IAM-derived set.",
        manifest,
    )


def fig3_main_comparison(manifest: list[tuple[str, str]]) -> None:
    if not FINAL_CMP.is_file():
        print(f"[skip] missing {FINAL_CMP}")
        return
    df = pd.read_csv(FINAL_CMP)
    # Normalize column names
    cols = {c.lower().replace(" ", "_").replace("#", "n"): c for c in df.columns}
    method_col = "Method" if "Method" in df.columns else df.columns[0]
    cer_col = "CER" if "CER" in df.columns else [c for c in df.columns if "cer" in c.lower()][0]
    time_col = (
        "Avg Time"
        if "Avg Time" in df.columns
        else [c for c in df.columns if "time" in c.lower()][0]
    )

    fig, ax1 = plt.subplots(figsize=(9, 5))
    x = np.arange(len(df))
    bars = ax1.bar(x, df[cer_col], color=sns.color_palette("deep", len(df)), label="Mean CER")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df[method_col], rotation=20, ha="right")
    ax1.set_ylabel("Mean CER")
    ax1.set_xlabel("Method")
    ax1.set_title("Main comparison: CER (bars) and average inference time (line)")

    ax2 = ax1.twinx()
    ax2.plot(x, df[time_col], color="black", marker="D", linewidth=2, label="Avg time (s)")
    ax2.set_ylabel("Average inference time (seconds)")

    # Combined legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    _save(
        fig,
        "fig3_main_comparison_cer_time.png",
        "Held-out custom test comparison (n=720): mean CER bars for single engines, majority vote, and the weighted regression router, with average inference time overlaid.",
        manifest,
    )
    del bars, cols


def fig4_ranking_weighted_vs_unweighted(manifest: list[tuple[str, str]]) -> None:
    # Numbers from essay / prior custom runs (documented baselines).
    data = pd.DataFrame(
        [
            {"subset": "Overall", "training": "Unweighted", "model": "Real router", "acc": 94.17},
            {"subset": "Overall", "training": "Unweighted", "model": "Always-TrOCR", "acc": 94.03},
            {"subset": "Overall", "training": "Sample-weighted", "model": "Real router", "acc": 93.47},
            {"subset": "Overall", "training": "Sample-weighted", "model": "Always-TrOCR", "acc": 94.03},
            {"subset": "Minority-only", "training": "Unweighted", "model": "Real router", "acc": 23.26},
            {"subset": "Minority-only", "training": "Unweighted", "model": "Always-TrOCR", "acc": 0.0},
            {"subset": "Minority-only", "training": "Sample-weighted", "model": "Real router", "acc": 34.88},
            {"subset": "Minority-only", "training": "Sample-weighted", "model": "Always-TrOCR", "acc": 0.0},
        ]
    )
    # 4 group labels on x as requested
    data["group"] = data["subset"] + "\n" + data["training"]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=data, x="group", y="acc", hue="model", ax=ax)
    ax.set_title("Ranking accuracy: real router vs always-TrOCR")
    ax.set_xlabel("Evaluation subset × training regime")
    ax.set_ylabel("Ranking accuracy (%)")
    ax.legend(title="Model")
    _save(
        fig,
        "fig4_ranking_acc_weighted_vs_unweighted.png",
        "Custom-test ranking accuracy for the real RandomForest router versus the trivial always-TrOCR baseline, overall and minority-only, under unweighted and sample-weighted training.",
        manifest,
    )


def fig5_minority_by_degradation(manifest: list[tuple[str, str]]) -> None:
    """Recompute minority correct/incorrect by degradation_type on custom test."""
    import joblib

    model_path = ROOT / "router" / "router_model_custom_weighted.joblib"
    if not model_path.is_file():
        model_path = ROOT / "router" / "router_model_custom.joblib"
    if not model_path.is_file():
        print("[skip] no custom router model for fig5")
        return

    df = pd.read_csv(CUSTOM_CSV)
    df = df.dropna(subset=TARGET_COLS).copy()
    paths = [
        ln.strip()
        for ln in CUSTOM_PATHS.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    n = min(len(df), len(paths))
    df = df.iloc[:n].copy()
    df["image_rel"] = paths[:n]

    payload = joblib.load(model_path)
    feat_cols = list(payload.get("feature_cols") or FEATURE_COLS_OLD)
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        print(f"[skip] fig5 needs features {missing}")
        return

    X = df[feat_cols].to_numpy(dtype=float)
    y = df[TARGET_COLS].to_numpy(dtype=float)
    idx = np.arange(len(df))
    _, _, _, y_test, _, idx_test = train_test_split(
        X, y, idx, test_size=0.2, random_state=42
    )
    pred = payload["model"].predict(X[idx_test])
    true_best = np.argmin(y_test, axis=1)
    pred_best = np.argmin(pred, axis=1)
    minority = true_best != 2
    if not minority.any():
        print("[skip] no minority rows")
        return

    rows = []
    for i, is_min in enumerate(minority):
        if not is_min:
            continue
        rel = df.iloc[idx_test[i]]["image_rel"]
        m = STEM_RE.match(Path(str(rel)).stem)
        dtype = m.group("dtype") if m else "unknown"
        correct = bool(true_best[i] == pred_best[i])
        rows.append({"degradation_type": dtype, "outcome": "correct" if correct else "incorrect"})
    out = pd.DataFrame(rows)
    counts = out.value_counts(["degradation_type", "outcome"]).reset_index(name="count")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=counts, x="degradation_type", y="count", hue="outcome", ax=ax)
    ax.set_title("Minority-case outcomes by degradation type")
    ax.set_xlabel("Degradation type")
    ax.set_ylabel("Count of minority test rows")
    ax.legend(title="Router prediction")
    _save(
        fig,
        "fig5_minority_by_degradation_type.png",
        "Counts of correctly versus incorrectly routed minority (non-TrOCR-win) custom test cases, broken down by degradation type.",
        manifest,
    )


def fig6_fusion_by_mode(manifest: list[tuple[str, str]]) -> None:
    if not FUSION_EVAL.is_file():
        print(f"[skip] missing {FUSION_EVAL}")
        return
    df = pd.read_csv(FUSION_EVAL)
    df = df[np.isfinite(df["fused_cer"])].copy()
    rows = []
    for mode, g in df.groupby("fuse_mode"):
        rows.append({"fuse_mode": mode, "metric": "Fused CER", "value": float(g["fused_cer"].mean())})
        rows.append(
            {"fuse_mode": mode, "metric": "Single higher-conf CER", "value": float(g["single_cer"].mean())}
        )
        rows.append(
            {
                "fuse_mode": mode,
                "metric": "Best-actual CER (ceiling)",
                "value": float(g["best_actual_cer"].mean()),
            }
        )
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=plot_df, x="fuse_mode", y="value", hue="metric", ax=ax)
    ax.set_title("Fusion evaluation by fuse mode")
    ax.set_xlabel("Fuse mode")
    ax.set_ylabel("Mean CER")
    ax.legend(title="Reference")
    _save(
        fig,
        "fig6_fusion_eval_by_mode.png",
        "Mean CER for fused output, higher-confidence single engine, and best-actual ceiling, split by confidence_fallback versus token_fuse modes.",
        manifest,
    )


def fig7_model_feature_comparison(manifest: list[tuple[str, str]]) -> None:
    if not MODEL_CMP.is_file():
        print(f"[skip] missing {MODEL_CMP} (run train_router --compare-models first)")
        return
    df = pd.read_csv(MODEL_CMP)
    df["label"] = df["model"].astype(str) + " / " + df["feature_set"].astype(str)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=df, x="label", y="minority_ranking_acc", ax=ax, color=sns.color_palette("deep")[0])
    ax.set_ylim(0, max(0.5, float(df["minority_ranking_acc"].max()) + 0.05))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_title("Minority-only ranking accuracy: RF vs XGB × feature sets")
    ax.set_xlabel("Model / feature set (old=6, new=10)")
    ax.set_ylabel("Minority-only ranking accuracy")
    for i, v in enumerate(df["minority_ranking_acc"]):
        ax.text(i, v + 0.01, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=9)
    _save(
        fig,
        "fig7_rf_xgb_feature_minority_acc.png",
        "Four-way comparison of minority-only ranking accuracy for RandomForest versus XGBoost under the original 6-D and expanded 10-D feature sets (sample-weighted custom training).",
        manifest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Make paper figures into results/.")
    parser.parse_args()
    manifest: list[tuple[str, str]] = []
    fig1_engine_cer_clean_vs_degraded(manifest)
    fig2_trocr_cer_vs_severity(manifest)
    fig3_main_comparison(manifest)
    fig4_ranking_weighted_vs_unweighted(manifest)
    fig5_minority_by_degradation(manifest)
    fig6_fusion_by_mode(manifest)
    fig7_model_feature_comparison(manifest)

    print("\n=== Figure manifest ===")
    for name, caption in manifest:
        print(f"- {name}: {caption}")
    man_path = RESULTS / "figure_manifest.txt"
    man_path.write_text(
        "\n".join(f"{n}\t{c}" for n, c in manifest) + "\n",
        encoding="utf-8",
    )
    print(f"\nWrote {man_path}")


if __name__ == "__main__":
    main()
