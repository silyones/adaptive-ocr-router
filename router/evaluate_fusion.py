"""Systematic fusion evaluation on predicted close-call custom rows.

Filters ``router_training_data_custom.csv`` to rows where the weighted router's
predicted top-2 CER gap is < ``--closeness-threshold`` (default 0.05), runs the
full ``route_image`` pipeline, and compares fused CER vs:
  (a) theoretical best = min(actual CER_tesseract/paddle/trocr) from the CSV
  (b) single-engine-alone = CER of the higher OCR-confidence engine among the
      two that were run (no fusion / no token blend)

Writes ``results/fusion_evaluation.csv`` and prints an aggregate summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.cer import calculate_cer  # noqa: E402
from router.router import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    ENGINE_NAMES,
    FEATURE_COLS,
    load_router,
    route_image,
)

CUSTOM_CSV = ROOT / "router" / "router_training_data_custom.csv"
CUSTOM_PATHS = Path(str(CUSTOM_CSV) + ".paths")
CUSTOM_GT = ROOT / "datasets" / "custom" / "ground_truth.csv"
CUSTOM_IMAGES = ROOT / "datasets" / "custom"
DEFAULT_OUT = ROOT / "results" / "fusion_evaluation.csv"


def _resolve_image(rel_path: str) -> Path:
    rel = rel_path.replace("\\", "/").lstrip("/")
    # Sidecar entries look like images/train_0000_blur_severe.png
    candidates = [
        CUSTOM_IMAGES / rel,
        CUSTOM_IMAGES / Path(rel).name,
        ROOT / rel,
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Image not found for path={rel_path!r}")


def load_close_call_rows(
    model_path: Path,
    closeness_threshold: float,
) -> pd.DataFrame:
    """Return custom rows whose predicted top-2 CER gap is under the threshold."""
    if not CUSTOM_CSV.is_file():
        raise FileNotFoundError(CUSTOM_CSV)
    if not CUSTOM_PATHS.is_file():
        raise FileNotFoundError(CUSTOM_PATHS)

    df = pd.read_csv(CUSTOM_CSV)
    paths = [
        ln.strip()
        for ln in CUSTOM_PATHS.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(paths) != len(df):
        raise ValueError(
            f"CSV rows ({len(df)}) != paths sidecar ({len(paths)})"
        )
    df = df.copy()
    df["image_rel"] = paths

    payload = joblib.load(model_path)
    model = payload["model"]
    feature_cols = list(payload.get("feature_cols") or FEATURE_COLS)
    engine_names = list(payload.get("engine_names") or ENGINE_NAMES)

    x = df[feature_cols].to_numpy(dtype=float)
    pred = np.asarray(model.predict(x), dtype=float)
    for i, name in enumerate(engine_names):
        df[f"pred_CER_{name}"] = pred[:, i]

    order = np.argsort(pred, axis=1)
    best = pred[np.arange(len(pred)), order[:, 0]]
    second = pred[np.arange(len(pred)), order[:, 1]]
    df["pred_gap"] = second - best
    df["pred_best_engine"] = [engine_names[i] for i in order[:, 0]]
    df["pred_second_engine"] = [engine_names[i] for i in order[:, 1]]

    close = df[df["pred_gap"] < closeness_threshold].copy()
    close["best_actual_cer"] = close[
        ["CER_tesseract", "CER_paddle", "CER_trocr"]
    ].min(axis=1)
    close["best_actual_engine"] = close[
        ["CER_tesseract", "CER_paddle", "CER_trocr"]
    ].idxmin(axis=1).str.replace("CER_", "", regex=False)
    return close.reset_index(drop=True)


def _load_gt_map() -> dict[str, str]:
    gt = pd.read_csv(CUSTOM_GT)
    # Normalize keys to forward-slash relative paths as in sidecar.
    out: dict[str, str] = {}
    for _, row in gt.iterrows():
        key = str(row["image_path"]).replace("\\", "/")
        out[key] = str(row["text"])
        out[Path(key).name] = str(row["text"])
    return out


def _higher_conf_output(engine_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    if not engine_outputs:
        raise ValueError("no engine outputs")
    if len(engine_outputs) == 1:
        return engine_outputs[0]

    def conf_key(eo: dict[str, Any]) -> float:
        c = eo.get("confidence")
        return float(c) if c is not None else 0.0

    return max(engine_outputs, key=conf_key)


def evaluate_row(
    row: pd.Series,
    payload: dict[str, Any],
    gt_map: dict[str, str],
    closeness_threshold: float,
    similarity_threshold: float,
) -> dict[str, Any]:
    rel = str(row["image_rel"])
    image_path = _resolve_image(rel)
    gt = gt_map.get(rel.replace("\\", "/")) or gt_map.get(image_path.name)
    if gt is None:
        raise KeyError(f"No ground truth for {rel}")

    result = route_image(
        image_path,
        closeness_threshold=closeness_threshold,
        similarity_threshold=similarity_threshold,
        payload=payload,
    )
    fused_text = result["text"]
    fused_cer = float(calculate_cer(gt, fused_text))

    higher = _higher_conf_output(result["engine_outputs"])
    single_text = higher["text"]
    single_cer = float(calculate_cer(gt, single_text))
    single_engine = higher["engine"]
    single_conf = higher.get("confidence")

    best_actual_cer = float(row["best_actual_cer"])
    fuse_info = result.get("fuse_info") or {}
    fuse_mode = str(fuse_info.get("mode") or ("single" if not result["fused"] else "unknown"))
    similarity = fuse_info.get("similarity")

    return {
        "image_path": rel,
        "ground_truth": gt,
        "pred_gap": float(row["pred_gap"]),
        "pred_best_engine": row["pred_best_engine"],
        "pred_second_engine": row["pred_second_engine"],
        "chosen_engines": ",".join(result["chosen_engines"]),
        "fused": bool(result["fused"]),
        "fuse_mode": fuse_mode,
        "similarity": float(similarity) if similarity is not None else float("nan"),
        "fused_text": fused_text,
        "fused_cer": fused_cer,
        "single_engine": single_engine,
        "single_confidence": float(single_conf) if single_conf is not None else float("nan"),
        "single_text": single_text,
        "single_cer": single_cer,
        "best_actual_engine": row["best_actual_engine"],
        "best_actual_cer": best_actual_cer,
        "fusion_beats_single": fused_cer < single_cer - 1e-12,
        "fusion_matches_best": fused_cer <= best_actual_cer + 1e-9,
        "CER_tesseract": float(row["CER_tesseract"]),
        "CER_paddle": float(row["CER_paddle"]),
        "CER_trocr": float(row["CER_trocr"]),
    }


def _print_summary(df: pd.DataFrame) -> None:
    n = len(df)
    if n == 0:
        print("No rows evaluated.")
        return

    mean_fused = float(df["fused_cer"].mean())
    mean_single = float(df["single_cer"].mean())
    mean_best = float(df["best_actual_cer"].mean())
    pct_beat = 100.0 * float(df["fusion_beats_single"].mean())
    pct_match = 100.0 * float(df["fusion_matches_best"].mean())

    print("\n=== Fusion evaluation summary (close-call rows) ===")
    print(f"  n_close_calls           : {n}")
    print(f"  mean fused CER          : {mean_fused:.4f}")
    print(f"  mean single-engine CER  : {mean_single:.4f}  (higher OCR-conf of top-2)")
    print(f"  mean best-actual CER    : {mean_best:.4f}  (theoretical ceiling)")
    print(f"  fusion < single         : {pct_beat:.1f}%")
    print(f"  fusion <= best-actual   : {pct_match:.1f}%")
    print(f"  mean fused - single     : {mean_fused - mean_single:+.4f}")
    print(f"  mean fused - best       : {mean_fused - mean_best:+.4f}")

    print("\n--- by fuse_mode ---")
    print(
        f"  {'mode':22s} {'n':>4s} {'mean_fused':>10s} {'mean_single':>11s} "
        f"{'%beat_single':>12s} {'%match_best':>11s}"
    )
    for mode, g in df.groupby("fuse_mode", sort=True):
        print(
            f"  {str(mode):22s} {len(g):4d} {g['fused_cer'].mean():10.4f} "
            f"{g['single_cer'].mean():11.4f} "
            f"{100.0 * g['fusion_beats_single'].mean():11.1f}% "
            f"{100.0 * g['fusion_matches_best'].mean():10.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate fusion on predicted close-call custom rows."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--closeness-threshold", type=float, default=0.05)
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on close-call rows (for smoke tests).",
    )
    args = parser.parse_args()

    close = load_close_call_rows(args.model, args.closeness_threshold)
    print(
        f"Close-call rows (pred gap < {args.closeness_threshold}): {len(close)} "
        f"(note: earlier '51' was the subset that also had actual CER gap < 0.05)"
    )
    if args.limit is not None:
        close = close.head(args.limit).copy()
        print(f"Evaluating first {len(close)} (--limit)")

    payload = load_router(args.model)
    gt_map = _load_gt_map()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for _, row in tqdm(close.iterrows(), total=len(close), desc="fusion-eval"):
        try:
            rec = evaluate_row(
                row,
                payload=payload,
                gt_map=gt_map,
                closeness_threshold=args.closeness_threshold,
                similarity_threshold=args.similarity_threshold,
            )
            rows.append(rec)
        except Exception as exc:  # noqa: BLE001 — keep going; log failure
            rows.append(
                {
                    "image_path": str(row["image_rel"]),
                    "error": f"{type(exc).__name__}: {exc}",
                    "fused_cer": float("nan"),
                    "single_cer": float("nan"),
                    "best_actual_cer": float(row["best_actual_cer"]),
                    "fuse_mode": "error",
                    "fusion_beats_single": False,
                    "fusion_matches_best": False,
                }
            )
        # Incremental save so a crash still leaves partial results.
        pd.DataFrame(rows).to_csv(args.output, index=False)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output, index=False)
    print(f"\nSaved {len(out_df)} rows -> {args.output}")

    n_err = 0
    if "error" in out_df.columns:
        n_err = int(
            out_df["error"].fillna("").astype(str).str.len().gt(0).sum()
        )
        if n_err:
            print(f"  errors: {n_err}")

    ok = out_df[np.isfinite(out_df["fused_cer"].to_numpy(dtype=float))].copy()
    _print_summary(ok)


if __name__ == "__main__":
    main()
