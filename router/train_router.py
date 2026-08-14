"""Train a multi-output CER regressor for OCR engine routing.

Predicts CER_tesseract / CER_paddle / CER_trocr from OpenCV image features.
At inference time the chosen engine is argmin(predicted CERs).

Supports --data iam | custom | combined (concatenate both with a source column).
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
IAM_CSV = ROOT / "router" / "router_training_data.csv"
CUSTOM_CSV = ROOT / "router" / "router_training_data_custom.csv"
DEFAULT_MODEL_DIR = ROOT / "router"

# RF + original 6 features outperformed XGBoost and the 10-feature set on
# minority-case ranking accuracy (34.88% vs 20.9-27.9%); kept as default.
# See results/ for the 4-way comparison.
FEATURE_COLS_OLD = [
    "blur",
    "contrast",
    "noise",
    "skew",
    "stroke_density",
    "illumination",
]
FEATURE_COLS_NEW = [
    "text_density",
    "avg_char_height",
    "line_spacing_estimate",
    "aspect_ratio",
]
FEATURE_COLS_ALL = FEATURE_COLS_OLD + FEATURE_COLS_NEW
# Back-compat alias used throughout this module / other scripts.
FEATURE_COLS = FEATURE_COLS_OLD

TARGET_COLS = ["CER_tesseract", "CER_paddle", "CER_trocr"]
ENGINE_NAMES = ["tesseract", "paddle", "trocr"]
DATA_MODES = ("iam", "custom", "combined")
MODEL_KINDS = ("rf", "xgb")
FEATURE_SETS = ("old", "new")
MIN_ROWS_DEFAULT = 30


class TrivialAlwaysTrocr:
    """Baseline that always predicts CER_trocr=0 and other engines = train means."""

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> TrivialAlwaysTrocr:
        del X
        self.means_ = np.asarray(y, dtype=float).mean(axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.means_ is None:
            raise RuntimeError("TrivialAlwaysTrocr must be fit before predict")
        n = len(X)
        out = np.tile(self.means_, (n, 1))
        out[:, 2] = 0.0
        return out


def _ranking_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    true_best = np.argmin(y_true, axis=1)
    pred_best = np.argmin(y_pred, axis=1)
    return float(np.mean(true_best == pred_best))


def _trocr_win_rate(y: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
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


def _default_model_path(
    data_mode: str,
    sample_weight: bool = False,
    model_kind: str = "rf",
    feature_set: str = "old",
) -> Path:
    parts = [f"router_model_{data_mode}"]
    if model_kind != "rf":
        parts.append(model_kind)
    if feature_set == "new":
        parts.append("feat10")
    if sample_weight:
        parts.append("weighted")
    return DEFAULT_MODEL_DIR / ("_".join(parts) + ".joblib")


def _resolve_feature_cols(feature_set: str) -> list[str]:
    feature_set = feature_set.lower().strip()
    if feature_set == "old":
        return list(FEATURE_COLS_OLD)
    if feature_set == "new":
        return list(FEATURE_COLS_ALL)
    raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")


def _make_estimator(model_kind: str, n_estimators: int, random_state: int) -> MultiOutputRegressor:
    model_kind = model_kind.lower().strip()
    if model_kind == "rf":
        base = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
    elif model_kind == "xgb":
        from xgboost import XGBRegressor

        base = XGBRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            objective="reg:squarederror",
            tree_method="hist",
        )
    else:
        raise ValueError(f"model_kind must be one of {MODEL_KINDS}, got {model_kind!r}")
    return MultiOutputRegressor(base)


def _minority_sample_weights(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Weight non-TrOCR-win rows by 1/minority_fraction; TrOCR-win rows weight=1."""
    true_best = np.argmin(y, axis=1)
    is_minority = true_best != 2
    n = len(y)
    n_min = int(is_minority.sum())
    if n_min == 0:
        return np.ones(n, dtype=float), 0.0, 1.0
    frac = n_min / n
    minority_weight = 1.0 / frac
    weights = np.ones(n, dtype=float)
    weights[is_minority] = minority_weight
    return weights, frac, minority_weight


def _print_minority_diagnosis(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Same core metrics as diagnose_minority_cases.py (no degradation labels)."""
    true_best = np.argmin(y_true, axis=1)
    pred_best = np.argmin(y_pred, axis=1)
    minority_mask = true_best != 2
    n_test = len(y_true)
    n_min = int(minority_mask.sum())

    print("\n=== Minority-case diagnosis (true best != trocr) ===")
    print(f"test rows: {n_test}")
    print(
        f"minority rows: {n_min} "
        f"({(n_min / n_test * 100) if n_test else 0:.2f}% of test)"
    )
    if n_min == 0:
        print("No minority rows — skip.")
        return {"n_minority": 0.0, "real_acc": float("nan"), "trivial_acc": 0.0}

    true_m = true_best[minority_mask]
    pred_m = pred_best[minority_mask]
    real_acc = float(np.mean(true_m == pred_m))
    trivial_acc = 0.0  # by construction Trocr is never true winner

    print(f"  real router ranking accuracy:  {real_acc * 100:.2f}%")
    print(f"  trivial always-TrOCR:          {trivial_acc * 100:.2f}%  (expect 0%)")
    print(f"  real vs trivial:               {(real_acc - trivial_acc) * 100:+.2f} pp")
    print("  (unweighted baseline from prior run: 23.26%)")

    print("\n  True best engine (minority):")
    for i, name in enumerate(ENGINE_NAMES):
        print(f"    true {name:10s}: {int((true_m == i).sum())}")
    print("\n  Real router predictions (minority):")
    for i, name in enumerate(ENGINE_NAMES):
        print(f"    predicted {name:10s}: {int((pred_m == i).sum())}")

    print("\n  True winner -> predicted (counts):")
    for ti, tname in enumerate(ENGINE_NAMES):
        if ti == 2:
            continue
        for pi, pname in enumerate(ENGINE_NAMES):
            c = int(((true_m == ti) & (pred_m == pi)).sum())
            if c:
                print(f"    true={tname:10s} -> pred={pname:10s}: {c}")

    return {
        "n_minority": float(n_min),
        "real_acc": real_acc,
        "trivial_acc": trivial_acc,
    }


def load_clean_dataframe(csv_path: Path, min_rows: int, source: str | None = None) -> pd.DataFrame:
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
            f"ERROR: only {after} clean rows in {csv_path.name} (need >= {min_rows})."
        )

    if source is not None:
        df["source"] = source
    elif "source" not in df.columns:
        df["source"] = "unknown"
    return df


def load_training_data(data_mode: str, min_rows: int) -> pd.DataFrame:
    data_mode = data_mode.lower().strip()
    if data_mode not in DATA_MODES:
        raise ValueError(f"--data must be one of {DATA_MODES}, got {data_mode!r}")

    if data_mode == "iam":
        return load_clean_dataframe(IAM_CSV, min_rows, source="iam")
    if data_mode == "custom":
        return load_clean_dataframe(CUSTOM_CSV, min_rows, source="custom")

    iam = load_clean_dataframe(IAM_CSV, min_rows=1, source="iam")
    custom = load_clean_dataframe(CUSTOM_CSV, min_rows=1, source="custom")
    # Align columns; ignore any extra GT metadata columns.
    cols = FEATURE_COLS + TARGET_COLS + ["source"]
    df = pd.concat([iam[cols], custom[cols]], ignore_index=True)
    print(
        f"Combined: {len(iam)} iam + {len(custom)} custom = {len(df)} rows "
        f"(iam={len(iam) / len(df) * 100:.1f}%, custom={len(custom) / len(df) * 100:.1f}%)"
    )
    if len(df) < min_rows:
        raise SystemExit(f"ERROR: combined clean rows {len(df)} < --min-rows {min_rows}")
    return df


def _subset_mask(sources: np.ndarray, label: str) -> np.ndarray:
    return sources == label


def _print_source_breakdown(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sources: np.ndarray,
) -> dict[str, float]:
    """Return ranking accuracy overall + per source."""
    out = {"overall": _ranking_accuracy(y_true, y_pred)}
    print(f"\n--- {model_name}: ranking accuracy by source ---")
    print(f"  {'subset':<12} {'n':>6}  {'TrOCR-win':>10}  {'ranking_acc':>12}")
    for label in ("overall", "iam", "custom"):
        if label == "overall":
            mask = np.ones(len(y_true), dtype=bool)
        else:
            mask = _subset_mask(sources, label)
            if not mask.any():
                print(f"  {label:<12} {0:>6}  {'n/a':>10}  {'n/a':>12}")
                out[label] = float("nan")
                continue
        yt = y_true[mask]
        yp = y_pred[mask]
        acc = _ranking_accuracy(yt, yp)
        win = _trocr_win_rate(yt)
        out[label] = acc
        print(f"  {label:<12} {mask.sum():>6}  {win * 100:>9.2f}%  {acc * 100:>11.2f}%")
    return out


def train_router(
    *,
    data_mode: str = "iam",
    model_path: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    min_rows: int = MIN_ROWS_DEFAULT,
    sample_weight: bool = False,
    model_kind: str = "rf",
    feature_set: str = "old",
    quiet_baselines: bool = False,
) -> tuple[Path, dict]:
    data_mode = data_mode.lower().strip()
    model_kind = model_kind.lower().strip()
    feature_set = feature_set.lower().strip()
    feature_cols = _resolve_feature_cols(feature_set)
    if model_path is None:
        model_path = _default_model_path(
            data_mode,
            sample_weight=sample_weight,
            model_kind=model_kind,
            feature_set=feature_set,
        )

    df = load_training_data(data_mode, min_rows)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise SystemExit(
            f"ERROR: training CSV missing feature columns {missing}. "
            f"Backfill with:\n"
            f"  uv run python router/build_router_dataset.py --dataset custom "
            f"--resume --features-only --max-images-per-run 20000"
        )

    sources_all = df["source"].astype(str).to_numpy()
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[TARGET_COLS].to_numpy(dtype=float)

    full_trocr_win = _trocr_win_rate(y)
    print(f"\nData mode: {data_mode} | model={model_kind} | features={feature_set} "
          f"({len(feature_cols)} cols) | sample_weight={sample_weight}")
    print(f"Full dataset TrOCR-win rate (argmin CER): {full_trocr_win * 100:.2f}%")
    for label in ("iam", "custom"):
        mask = sources_all == label
        if mask.any():
            print(
                f"  {label}-origin TrOCR-win (full): "
                f"{_trocr_win_rate(y[mask]) * 100:.2f}% (n={mask.sum()})"
            )

    X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
        X,
        y,
        sources_all,
        test_size=test_size,
        random_state=random_state,
    )
    del src_train  # unused beyond split consistency
    test_trocr_win = _trocr_win_rate(y_test)
    print(
        f"Split: train={len(X_train)} test={len(X_test)} "
        f"(test_size={test_size}, random_state={random_state})"
    )
    print(
        f"Test-set TrOCR-win rate overall: {test_trocr_win * 100:.2f}% "
        f"(full={full_trocr_win * 100:.2f}%)"
    )
    for label in ("iam", "custom"):
        mask = src_test == label
        if mask.any():
            print(
                f"  test {label}-origin TrOCR-win: "
                f"{_trocr_win_rate(y_test[mask]) * 100:.2f}% (n={mask.sum()})"
            )

    train_weights: np.ndarray | None = None
    if sample_weight:
        train_weights, frac, mw = _minority_sample_weights(y_train)
        n_min = int((np.argmin(y_train, axis=1) != 2).sum())
        print(
            f"\nSample weights (train): minority_frac={frac * 100:.2f}% "
            f"(n={n_min}/{len(y_train)}) | minority_weight={mw:.2f} | "
            f"majority_weight=1.0 | mean_weight={float(train_weights.mean()):.3f}"
        )

    # --- Real router ---
    real = _make_estimator(model_kind, n_estimators, random_state)
    # MultiOutputRegressor.fit forwards sample_weight to each base estimator.
    if train_weights is not None:
        real.fit(X_train, y_train, sample_weight=train_weights)
    else:
        real.fit(X_train, y_train)
    real_pred = real.predict(X_test)
    real_label = f"{model_kind.upper()} (real router, {feature_set})"
    real_acc = _print_model_report(real_label, y_test, real_pred)
    real_by_src = _print_source_breakdown(real_label, y_test, real_pred, src_test)
    minority_metrics = _print_minority_diagnosis(y_test, real_pred)
    engine_errors = _per_engine_errors(y_test, real_pred)

    if not quiet_baselines:
        # --- Dummy mean baseline ---
        dummy = MultiOutputRegressor(DummyRegressor(strategy="mean"))
        dummy.fit(X_train, y_train)
        dummy_pred = dummy.predict(X_test)
        dummy_acc = _print_model_report("DummyRegressor(mean)", y_test, dummy_pred)
        dummy_by_src = _print_source_breakdown(
            "DummyRegressor(mean)", y_test, dummy_pred, src_test
        )

        # --- Always-TrOCR trivial baseline ---
        trivial = TrivialAlwaysTrocr()
        trivial.fit(X_train, y_train)
        trivial_pred = trivial.predict(X_test)
        trivial_acc = _print_model_report("Trivial always-TrOCR", y_test, trivial_pred)
        trivial_by_src = _print_source_breakdown(
            "Trivial always-TrOCR", y_test, trivial_pred, src_test
        )

        print("\n=== Ranking accuracy summary (overall + by source) ===")
        header = f"{'model':<28} {'overall':>10} {'iam':>10} {'custom':>10}"
        print(header)
        print("-" * len(header))
        for name, by_src in (
            (real_label, real_by_src),
            ("DummyRegressor(mean)", dummy_by_src),
            ("Trivial always-TrOCR", trivial_by_src),
        ):
            def fmt(v: float) -> str:
                return "n/a" if not np.isfinite(v) else f"{v * 100:.2f}%"

            print(
                f"{name:<28} {fmt(by_src['overall']):>10} "
                f"{fmt(by_src['iam']):>10} {fmt(by_src['custom']):>10}"
            )
    else:
        dummy_acc = float("nan")
        trivial_acc = float("nan")
        dummy_by_src = {}
        trivial_by_src = {}

    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": real,
        "feature_cols": feature_cols,
        "feature_set": feature_set,
        "model_kind": model_kind,
        "target_cols": TARGET_COLS,
        "engine_names": ENGINE_NAMES,
        "data_mode": data_mode,
        "sample_weight": sample_weight,
        "metrics": {
            "ranking_accuracy": real_acc,
            "dummy_ranking_accuracy": dummy_acc,
            "trivial_ranking_accuracy": trivial_acc,
            "ranking_by_source": real_by_src,
            "dummy_ranking_by_source": dummy_by_src,
            "trivial_ranking_by_source": trivial_by_src,
            "test_trocr_win_rate": test_trocr_win,
            "full_trocr_win_rate": full_trocr_win,
            "minority": minority_metrics,
            "per_engine": engine_errors,
        },
    }
    joblib.dump(payload, model_path)
    print(f"\nSaved real router to {model_path}")
    return model_path, payload


def compare_model_feature_combos(
    *,
    data_mode: str = "custom",
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
    min_rows: int = MIN_ROWS_DEFAULT,
    sample_weight: bool = True,
    best_path: Path | None = None,
) -> Path:
    """Train rf/xgb × old/new features; save best minority ranking model."""
    if best_path is None:
        best_path = DEFAULT_MODEL_DIR / "router_model_best.joblib"

    rows: list[dict] = []
    payloads: dict[tuple[str, str], dict] = {}

    print("\n=== Part B: RF vs XGB × old-6 vs new-10 features ===")
    print(f"data={data_mode} sample_weight={sample_weight} random_state={random_state}")

    for model_kind in MODEL_KINDS:
        for feature_set in FEATURE_SETS:
            path, payload = train_router(
                data_mode=data_mode,
                test_size=test_size,
                random_state=random_state,
                n_estimators=n_estimators,
                min_rows=min_rows,
                sample_weight=sample_weight,
                model_kind=model_kind,
                feature_set=feature_set,
                quiet_baselines=True,
            )
            metrics = payload["metrics"]
            minority = metrics.get("minority") or {}
            per_engine = metrics.get("per_engine") or {}
            row = {
                "model": model_kind,
                "feature_set": feature_set,
                "n_features": len(payload["feature_cols"]),
                "overall_ranking_acc": metrics["ranking_accuracy"],
                "minority_ranking_acc": minority.get("real_acc", float("nan")),
                "path": str(path),
            }
            for eng in ENGINE_NAMES:
                err = per_engine.get(eng) or {}
                row[f"{eng}_mae"] = err.get("mae", float("nan"))
                row[f"{eng}_rmse"] = err.get("rmse", float("nan"))
            rows.append(row)
            payloads[(model_kind, feature_set)] = payload

    print("\n=== Comparison table ===")
    print(
        f"{'model':<5} {'feats':<5} {'n':>3} {'overall':>10} {'minority':>10} "
        f"{'tess_MAE':>9} {'pad_MAE':>9} {'tro_MAE':>9}"
    )
    print("-" * 78)
    for r in rows:
        print(
            f"{r['model']:<5} {r['feature_set']:<5} {r['n_features']:>3} "
            f"{r['overall_ranking_acc'] * 100:9.2f}% "
            f"{r['minority_ranking_acc'] * 100:9.2f}% "
            f"{r['tesseract_mae']:9.4f} {r['paddle_mae']:9.4f} {r['trocr_mae']:9.4f}"
        )

    # Best by minority-only ranking accuracy (nan-safe).
    valid = [r for r in rows if np.isfinite(r["minority_ranking_acc"])]
    if not valid:
        raise SystemExit("No valid minority ranking scores to pick a winner")
    winner = max(valid, key=lambda r: r["minority_ranking_acc"])
    # Tie-break: higher overall, then prefer xgb/new for novelty? Just overall then.
    ties = [
        r for r in valid
        if abs(r["minority_ranking_acc"] - winner["minority_ranking_acc"]) < 1e-12
    ]
    if len(ties) > 1:
        winner = max(ties, key=lambda r: (r["overall_ranking_acc"], r["n_features"]))

    win_payload = payloads[(winner["model"], winner["feature_set"])]
    win_payload["metrics"]["comparison_rows"] = rows
    win_payload["metrics"]["comparison_winner"] = {
        "model": winner["model"],
        "feature_set": winner["feature_set"],
        "minority_ranking_acc": winner["minority_ranking_acc"],
        "overall_ranking_acc": winner["overall_ranking_acc"],
        "reason": (
            f"highest minority-only ranking accuracy "
            f"({winner['minority_ranking_acc'] * 100:.2f}%) among rf/xgb × old/new"
        ),
    }
    best_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(win_payload, best_path)

    # Also save comparison CSV for paper plots.
    cmp_csv = ROOT / "results" / "model_feature_comparison.csv"
    cmp_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cmp_csv, index=False)

    print(
        f"\nWinner: model={winner['model']} feature_set={winner['feature_set']} "
        f"({winner['n_features']} features) | "
        f"minority={winner['minority_ranking_acc'] * 100:.2f}% | "
        f"overall={winner['overall_ranking_acc'] * 100:.2f}%"
    )
    print(f"Reason: {win_payload['metrics']['comparison_winner']['reason']}")
    print(f"Saved best model -> {best_path}")
    print(f"Saved comparison table -> {cmp_csv}")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OCR router CER regressor.")
    parser.add_argument(
        "--data",
        type=str,
        default="iam",
        choices=DATA_MODES,
        help='Training corpus: "iam", "custom", or "combined" (default: iam).',
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Deprecated: ignored when --data is set. Kept for back-compat.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="joblib output path (default: router/router_model_<data>[_weighted].joblib).",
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
    parser.add_argument(
        "--sample-weight",
        action="store_true",
        help=(
            "Upweight train rows where true best engine is not TrOCR "
            "(weight = 1 / minority_fraction); saves *_weighted.joblib."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="rf",
        choices=MODEL_KINDS,
        help='Base regressor: "rf" (RandomForest, default) or "xgb" (XGBoost).',
    )
    parser.add_argument(
        "--feature-set",
        "--features",
        dest="feature_set",
        type=str,
        default="old",
        choices=FEATURE_SETS,
        help=(
            'Feature set: "old" (6, default winning config) or "new" '
            "(10 = old + layout features)."
        ),
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help=(
            "Run rf/xgb × old/new on --data, print comparison table, "
            "save best minority model as router_model_best.joblib."
        ),
    )
    args = parser.parse_args()

    if args.csv is not None:
        print(
            f"[warn] --csv is ignored; use --data {{iam,custom,combined}}. "
            f"(got --csv={args.csv})"
        )

    if args.compare_models:
        data_mode = args.data if args.data else "custom"
        compare_model_feature_combos(
            data_mode=data_mode,
            test_size=args.test_size,
            random_state=args.random_state,
            n_estimators=args.n_estimators,
            min_rows=args.min_rows,
            sample_weight=True,  # paper comparison vs weighted RF baseline
        )
        return

    train_router(
        data_mode=args.data,
        model_path=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        min_rows=args.min_rows,
        sample_weight=args.sample_weight,
        model_kind=args.model,
        feature_set=args.feature_set,
    )


if __name__ == "__main__":
    main()
