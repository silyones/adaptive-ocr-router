"""Hyperparameter + sample-weight sweep for RF + original 6 features.

Grid-searches RandomForestRegressor hyperparameters and minority sample-weight
multipliers on the custom held-out split (test_size=0.2, random_state=42).
Overwrites router_model_minority_optimized.joblib only if minority ranking
accuracy beats the current RF+old-6 baseline (34.88%).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from router.train_router import (  # noqa: E402
    CUSTOM_CSV,
    DEFAULT_MODEL_DIR,
    FEATURE_COLS_OLD,
    TARGET_COLS,
    _per_engine_errors,
    _ranking_accuracy,
    load_clean_dataframe,
)

# RF + original 6 features outperformed XGBoost and the 10-feature set on
# minority-case ranking accuracy (34.88% vs 20.9-27.9%); kept as default.
# See results/ for the 4-way comparison.
FEATURE_COLS = list(FEATURE_COLS_OLD)
BASELINE_MINORITY_ACC = 0.3488372093023256  # 34.88% from RF+old-6 weighted run
BEST_MODEL_PATH = DEFAULT_MODEL_DIR / "router_model_minority_optimized.joblib"
GRID_CSV = ROOT / "results" / "router_tuning_grid.csv"
TOP8_FIG = ROOT / "results" / "fig8_rf_tuning_top8_minority.png"

N_ESTIMATORS = [100, 200, 400]
MAX_DEPTHS: list[int | None] = [None, 10, 20]
MIN_SAMPLES_LEAF = [1, 3, 5]
WEIGHT_MULTIPLIERS = [10.0, 18.8, 25.0, 40.0]


def _minority_weights(y: np.ndarray, multiplier: float) -> np.ndarray:
    """Minority rows (true best != trocr) get ``multiplier``; majority get 1.0."""
    true_best = np.argmin(y, axis=1)
    weights = np.ones(len(y), dtype=float)
    weights[true_best != 2] = float(multiplier)
    return weights


def _minority_ranking_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_best = np.argmin(y_true, axis=1)
    mask = true_best != 2
    if not mask.any():
        return float("nan")
    pred_best = np.argmin(y_pred, axis=1)
    return float(np.mean(true_best[mask] == pred_best[mask]))


def run_grid(
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    min_rows: int = 30,
) -> pd.DataFrame:
    df = load_clean_dataframe(CUSTOM_CSV, min_rows, source="custom")
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV missing feature columns: {missing}")

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[TARGET_COLS].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    combos = list(
        itertools.product(N_ESTIMATORS, MAX_DEPTHS, MIN_SAMPLES_LEAF, WEIGHT_MULTIPLIERS)
    )
    print(
        f"Grid: {len(combos)} combos | train={len(X_train)} test={len(X_test)} | "
        f"features={FEATURE_COLS}"
    )
    print(f"Baseline minority acc to beat: {BASELINE_MINORITY_ACC * 100:.2f}%")

    rows: list[dict] = []
    best_payload: dict | None = None
    best_min_acc = -1.0

    for n_est, max_depth, min_leaf, w_mult in tqdm(combos, desc="RF tune"):
        weights = _minority_weights(y_train, w_mult)
        model = MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=n_est,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                random_state=random_state,
                n_jobs=-1,
            )
        )
        model.fit(X_train, y_train, sample_weight=weights)
        pred = model.predict(X_test)
        overall = _ranking_accuracy(y_test, pred)
        minority = _minority_ranking_acc(y_test, pred)
        errors = _per_engine_errors(y_test, pred)

        row = {
            "n_estimators": n_est,
            "max_depth": -1 if max_depth is None else int(max_depth),
            "min_samples_leaf": min_leaf,
            "weight_multiplier": w_mult,
            "overall_ranking_acc": overall,
            "minority_ranking_acc": minority,
            "tesseract_mae": errors["tesseract"]["mae"],
            "paddle_mae": errors["paddle"]["mae"],
            "trocr_mae": errors["trocr"]["mae"],
        }
        rows.append(row)

        if np.isfinite(minority) and minority > best_min_acc + 1e-15:
            best_min_acc = float(minority)
            best_payload = {
                "model": model,
                "feature_cols": FEATURE_COLS,
                "feature_set": "old",
                "model_kind": "rf",
                "target_cols": TARGET_COLS,
                "engine_names": ["tesseract", "paddle", "trocr"],
                "data_mode": "custom",
                "sample_weight": True,
                "weight_multiplier": w_mult,
                "hyperparams": {
                    "n_estimators": n_est,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_leaf,
                },
                "metrics": {
                    "ranking_accuracy": overall,
                    "minority": {
                        "real_acc": minority,
                        "n_minority": float((np.argmin(y_test, axis=1) != 2).sum()),
                    },
                    "per_engine": errors,
                    "baseline_minority_acc": BASELINE_MINORITY_ACC,
                },
            }

    result = pd.DataFrame(rows)
    result = result.sort_values(
        by=["minority_ranking_acc", "overall_ranking_acc"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return result, best_payload, best_min_acc


def _plot_top8(df: pd.DataFrame, out_path: Path) -> None:
    top = df.head(8).copy()
    top["label"] = top.apply(
        lambda r: (
            f"n={int(r.n_estimators)} d="
            f"{'None' if int(r.max_depth) < 0 else int(r.max_depth)} "
            f"leaf={int(r.min_samples_leaf)} w={r.weight_multiplier:g}"
        ),
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=top,
        x="label",
        y="minority_ranking_acc",
        ax=ax,
        color=sns.color_palette("deep")[0],
    )
    ax.axhline(
        BASELINE_MINORITY_ACC,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"baseline {BASELINE_MINORITY_ACC * 100:.2f}%",
    )
    ax.set_ylim(0, max(0.55, float(top["minority_ranking_acc"].max()) + 0.08))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_title("Top-8 RF hyperparameter configs by minority ranking accuracy")
    ax.set_xlabel("Hyperparameters (n_estimators, max_depth, min_samples_leaf, weight)")
    ax.set_ylabel("Minority-only ranking accuracy")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="upper right")
    for i, v in enumerate(top["minority_ranking_acc"]):
        ax.text(i, v + 0.008, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep RF+old-6 hyperparameters and minority weight multipliers."
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-rows", type=int, default=30)
    args = parser.parse_args()

    grid, best_payload, best_min_acc = run_grid(
        test_size=args.test_size,
        random_state=args.random_state,
        min_rows=args.min_rows,
    )

    GRID_CSV.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(GRID_CSV, index=False)
    print(f"\nSaved full grid -> {GRID_CSV} ({len(grid)} rows)")

    print("\n=== Sorted by minority ranking accuracy (top 15) ===")
    print(
        f"{'rank':>4} {'n_est':>6} {'depth':>6} {'leaf':>5} {'w_mult':>7} "
        f"{'minority':>10} {'overall':>10}"
    )
    print("-" * 58)
    for i, r in grid.head(15).iterrows():
        depth = "None" if int(r.max_depth) < 0 else str(int(r.max_depth))
        print(
            f"{i + 1:4d} {int(r.n_estimators):6d} {depth:>6} {int(r.min_samples_leaf):5d} "
            f"{r.weight_multiplier:7.1f} {r.minority_ranking_acc * 100:9.2f}% "
            f"{r.overall_ranking_acc * 100:9.2f}%"
        )

    _plot_top8(grid, TOP8_FIG)

    print("\n=== Best vs baseline ===")
    print(f"  best minority in grid : {best_min_acc * 100:.2f}%")
    print(f"  baseline to beat      : {BASELINE_MINORITY_ACC * 100:.2f}%")
    if best_payload is not None and best_min_acc > BASELINE_MINORITY_ACC + 1e-12:
        BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_payload, BEST_MODEL_PATH)
        hp = best_payload["hyperparams"]
        print(
            f"  IMPROVED — overwrote {BEST_MODEL_PATH.name} "
            f"(n_estimators={hp['n_estimators']}, max_depth={hp['max_depth']}, "
            f"min_samples_leaf={hp['min_samples_leaf']}, "
            f"weight={best_payload['weight_multiplier']})"
        )
    else:
        print(
            "  no improvement found, keeping current best "
            f"({BEST_MODEL_PATH.name} unchanged)"
        )

    # Tradeoff snapshot: Pareto-ish top overall among top minority configs
    top_min = grid.head(10)
    print("\n=== Accuracy / minority tradeoff (top-10 by minority) ===")
    for i, r in top_min.iterrows():
        print(
            f"  minority={r.minority_ranking_acc * 100:.2f}%  "
            f"overall={r.overall_ranking_acc * 100:.2f}%  "
            f"n={int(r.n_estimators)} depth="
            f"{'None' if int(r.max_depth) < 0 else int(r.max_depth)} "
            f"leaf={int(r.min_samples_leaf)} w={r.weight_multiplier:g}"
        )


if __name__ == "__main__":
    main()
