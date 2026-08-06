"""Train a multi-output CER regressor for OCR engine routing.

Predicts CER_tesseract / CER_paddle / CER_trocr from OpenCV image features.
At inference time the chosen engine is argmin(predicted CERs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "router" / "router_training_data.csv"
DEFAULT_MODEL = ROOT / "router" / "router_model.joblib"

FEATURE_COLS = [
    "blur",
    "contrast",
    "noise",
    "skew",
    "stroke_density",
    "illumination",
]
TARGET_COLS = ["CER_tesseract", "CER_paddle", "CER_trocr"]
ENGINE_NAMES = ["tesseract", "paddle", "trocr"]
MIN_ROWS_DEFAULT = 30


class TrivialAlwaysTrocr:
    """Baseline that always predicts CER_trocr=0 and other engines = train means.

    Simulates a router that always picks TrOCR (lowest predicted CER).
    """

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> TrivialAlwaysTrocr:
        del X  # features unused
        self.means_ = np.asarray(y, dtype=float).mean(axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None:
            raise RuntimeError("TrivialAlwaysTrocr must be fit before predict")
        n = len(X)
        out = np.tile(self.means_, (n, 1))
        # Always make TrOCR the predicted winner.
        out[:, 2] = 0.0
        return out


def _ranking_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_best = np.argmin(y_true, axis=1)
    pred_best = np.argmin(y_pred, axis=1)
    return float(np.mean(true_best == pred_best))


def _trocr_win_rate(y: np.ndarray) -> float:
    return float(np.mean(np.argmin(y, axis=1) == 2))


def _per_engine_errors(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for i, name in enumerate(ENGINE_NAMES):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        metrics[name] = {"mae": mae, "rmse": rmse}
    return metrics


def _print_model_report(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    print(f"\n=== {name} ===")
    errors = _per_engine_errors(y_true, y_pred)
    for eng in ENGINE_NAMES:
        print(f"  {eng:10s}  MAE={errors[eng]['mae']:.4f}  RMSE={errors[eng]['rmse']:.4f}")
    acc = _ranking_accuracy(y_true, y_pred)
    print(f"  ranking_accuracy (argmin match): {acc * 100:.2f}%")
    return acc


def load_clean_dataframe(csv_path: Path, min_rows: int) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing training CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    before = len(df)
    needed = FEATURE_COLS + TARGET_COLS
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing columns: {missing_cols}")

    df = df.dropna(subset=TARGET_COLS).copy()
    after = len(df)
    print(f"Loaded {before} rows from {csv_path.name}; {after} remain after dropping CER NaNs")

    if after < min_rows:
        raise SystemExit(
            f"ERROR: only {after} clean rows (need >= {min_rows}). "
            "Build more data with router/run_until_done.py before training."
        )
    return df


def train_router(
    *,
    csv_path: Path = DEFAULT_CSV,
    model_path: Path = DEFAULT_MODEL,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    min_rows: int = MIN_ROWS_DEFAULT,
) -> Path:
    df = load_clean_dataframe(csv_path, min_rows)

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[TARGET_COLS].to_numpy(dtype=float)

    full_trocr_win = _trocr_win_rate(y)
    print(f"Full dataset TrOCR-win rate (argmin CER): {full_trocr_win * 100:.2f}%")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    test_trocr_win = _trocr_win_rate(y_test)
    print(
        f"Split: train={len(X_train)} test={len(X_test)} "
        f"(test_size={test_size}, random_state={random_state})"
    )
    print(
        f"Test-set TrOCR-win rate: {test_trocr_win * 100:.2f}% "
        f"(full={full_trocr_win * 100:.2f}%)"
    )

    # --- Real router ---
    real = MultiOutputRegressor(
        RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    )
    real.fit(X_train, y_train)
    real_pred = real.predict(X_test)
    real_acc = _print_model_report("RandomForest (real router)", y_test, real_pred)

    # --- Dummy mean baseline ---
    dummy = MultiOutputRegressor(DummyRegressor(strategy="mean"))
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    dummy_acc = _print_model_report("DummyRegressor(mean)", y_test, dummy_pred)

    # --- Always-TrOCR trivial baseline ---
    trivial = TrivialAlwaysTrocr()
    trivial.fit(X_train, y_train)
    trivial_pred = trivial.predict(X_test)
    trivial_acc = _print_model_report("Trivial always-TrOCR", y_test, trivial_pred)

    print("\n=== Ranking accuracy summary ===")
    print(f"{'model':<28} {'ranking_acc':>12}")
    print("-" * 42)
    rows = [
        ("RandomForest (real)", real_acc),
        ("DummyRegressor(mean)", dummy_acc),
        ("Trivial always-TrOCR", trivial_acc),
    ]
    for name, acc in rows:
        print(f"{name:<28} {acc * 100:>11.2f}%")

    best_name, best_acc = max(rows, key=lambda r: r[1])
    delta_vs_trivial = (real_acc - trivial_acc) * 100
    delta_vs_dummy = (real_acc - dummy_acc) * 100
    print(
        f"\nBest ranking model: {best_name} ({best_acc * 100:.2f}%). "
        f"Real vs trivial: {delta_vs_trivial:+.2f} pp; "
        f"real vs dummy: {delta_vs_dummy:+.2f} pp."
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": real,
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "engine_names": ENGINE_NAMES,
        "metrics": {
            "ranking_accuracy": real_acc,
            "dummy_ranking_accuracy": dummy_acc,
            "trivial_ranking_accuracy": trivial_acc,
            "test_trocr_win_rate": test_trocr_win,
            "full_trocr_win_rate": full_trocr_win,
        },
    }
    joblib.dump(payload, model_path)
    print(f"\nSaved real router to {model_path}")
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OCR router CER regressor.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Training CSV path")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"joblib output path (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument(
        "--min-rows",
        type=int,
        default=MIN_ROWS_DEFAULT,
        help=f"Abort if clean rows < N (default: {MIN_ROWS_DEFAULT})",
    )
    args = parser.parse_args()

    train_router(
        csv_path=args.csv,
        model_path=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        min_rows=args.min_rows,
    )


if __name__ == "__main__":
    main()
