"""Diagnose router behavior on minority (non-TrOCR-win) custom test rows.

Uses the same train/test split as train_router.py (--data custom) so results
match that run. Measures whether the real model ever picks tesseract/paddle
when they are actually best — independent of majority TrOCR accuracy.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CUSTOM_CSV = ROOT / "router" / "router_training_data_custom.csv"
DEFAULT_MODEL = ROOT / "router" / "router_model_custom.joblib"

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

STEM_RE = re.compile(
    r"^(?P<base>.+)_(?P<dtype>blur|noise|lighting|skew|downscale|jpeg)_"
    r"(?P<severity>mild|moderate|severe)$"
)


def _paths_sidecar(csv_path: Path) -> Path:
    return csv_path.with_suffix(csv_path.suffix + ".paths")


def _load_aligned_paths(csv_path: Path, n_rows: int) -> list[str | None]:
    sidecar = _paths_sidecar(csv_path)
    if not sidecar.exists():
        print(f"[warn] missing paths sidecar {sidecar.name}; degradation labels unavailable")
        return [None] * n_rows
    paths = [
        line.strip()
        for line in sidecar.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(paths) != n_rows:
        print(
            f"[warn] CSV rows ({n_rows}) != paths ({len(paths)}); "
            f"using min length={min(n_rows, len(paths))}"
        )
    out: list[str | None] = []
    for i in range(n_rows):
        out.append(paths[i] if i < len(paths) else None)
    return out


def _parse_degradation(image_rel: str | None) -> tuple[str, str]:
    if not image_rel:
        return ("unknown", "unknown")
    stem = Path(image_rel).stem
    m = STEM_RE.match(stem)
    if not m:
        return ("unknown", "unknown")
    return m.group("dtype"), m.group("severity")


def _ranking_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(np.argmin(y_true, axis=1) == np.argmin(y_pred, axis=1)))


def diagnose(
    *,
    csv_path: Path = CUSTOM_CSV,
    model_path: Path = DEFAULT_MODEL,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing {model_path}. Train first:\n"
            f"  uv run python router/train_router.py --data custom"
        )

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=TARGET_COLS).copy()
    paths = _load_aligned_paths(csv_path, len(df))

    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y = df[TARGET_COLS].to_numpy(dtype=float)
    # Match train_router.py --data custom: also split a sources vector of "custom".
    sources = np.array(["custom"] * len(df))
    indices = np.arange(len(df))

    (
        X_train,
        X_test,
        y_train,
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
    del X_train, y_train, _src_train, _src_test, _idx_train

    payload = joblib.load(model_path)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    y_pred = np.asarray(model.predict(X_test), dtype=float)

    true_best = np.argmin(y_test, axis=1)
    pred_best = np.argmin(y_pred, axis=1)
    minority_mask = true_best != 2  # not trocr
    n_test = len(y_test)
    n_min = int(minority_mask.sum())

    print("=== Minority-case diagnosis (custom test split) ===")
    print(f"csv: {csv_path}")
    print(f"model: {model_path}")
    print(f"split: test_size={test_size}, random_state={random_state}")
    print(f"test rows: {n_test}")
    print(
        f"minority rows (true best != trocr): {n_min} "
        f"({n_min / n_test * 100:.2f}% of test)"
    )

    if n_min == 0:
        print("No minority rows in this test split — nothing further to report.")
        return

    true_m = true_best[minority_mask]
    pred_m = pred_best[minority_mask]
    idx_m = idx_test[minority_mask]

    # Trivial always-TrOCR predicts engine index 2 for every row.
    trivial_pred = np.full(n_min, 2, dtype=int)
    real_acc = float(np.mean(true_m == pred_m))
    trivial_acc = float(np.mean(true_m == trivial_pred))

    print("\n=== Ranking accuracy on minority rows only ===")
    print(f"  real router:           {real_acc * 100:.2f}%")
    print(f"  trivial always-TrOCR:  {trivial_acc * 100:.2f}%  (expect 0%)")
    print(f"  real vs trivial:       {(real_acc - trivial_acc) * 100:+.2f} pp")

    print("\n=== True best engine (minority) ===")
    for i, name in enumerate(ENGINE_NAMES):
        print(f"  true {name:10s}: {int((true_m == i).sum())}")

    print("\n=== Real router predictions (minority) ===")
    for i, name in enumerate(ENGINE_NAMES):
        print(f"  predicted {name:10s}: {int((pred_m == i).sum())}")

    # Confusion-style: true winner -> predicted
    print("\n=== True winner -> predicted (counts) ===")
    for ti, tname in enumerate(ENGINE_NAMES):
        if ti == 2:
            continue
        for pi, pname in enumerate(ENGINE_NAMES):
            c = int(((true_m == ti) & (pred_m == pi)).sum())
            if c:
                print(f"  true={tname:10s} -> pred={pname:10s}: {c}")

    # Degradation breakdown
    rows_meta = []
    for j, row_i in enumerate(idx_m):
        dtype, sev = _parse_degradation(paths[int(row_i)])
        rows_meta.append(
            {
                "true": ENGINE_NAMES[int(true_m[j])],
                "pred": ENGINE_NAMES[int(pred_m[j])],
                "correct": bool(true_m[j] == pred_m[j]),
                "degradation_type": dtype,
                "degradation_severity": sev,
                "image_path": paths[int(row_i)],
            }
        )
    meta = pd.DataFrame(rows_meta)

    print("\n=== Minority rows by degradation_type x severity ===")
    if meta["degradation_type"].eq("unknown").all():
        print("  (no degradation labels available — missing/unparseable paths)")
    else:
        pivot = (
            meta.groupby(["degradation_type", "degradation_severity"])
            .size()
            .unstack(fill_value=0)
        )
        print(pivot.to_string())

        print("\n=== Minority correct/incorrect by degradation_type ===")
        for dtype, g in meta.groupby("degradation_type"):
            n = len(g)
            n_ok = int(g["correct"].sum())
            print(f"  {dtype:12s}: {n_ok}/{n} correct ({n_ok / n * 100:.1f}%)")

        print("\n=== Minority correct/incorrect by degradation_severity ===")
        for sev, g in meta.groupby("degradation_severity"):
            n = len(g)
            n_ok = int(g["correct"].sum())
            print(f"  {sev:12s}: {n_ok}/{n} correct ({n_ok / n * 100:.1f}%)")

    print("\n=== Sample minority rows (up to 15) ===")
    show = meta.head(15)
    for _, r in show.iterrows():
        mark = "OK" if r["correct"] else "MISS"
        print(
            f"  [{mark}] true={r['true']:10s} pred={r['pred']:10s}  "
            f"{r['degradation_type']}/{r['degradation_severity']}  {r['image_path']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose router predictions on non-TrOCR-win custom test rows."
    )
    parser.add_argument("--csv", type=Path, default=CUSTOM_CSV)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    diagnose(
        csv_path=args.csv,
        model_path=args.model,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
