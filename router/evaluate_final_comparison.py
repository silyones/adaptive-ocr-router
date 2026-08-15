"""Main results table: single engines vs majority-vote vs weighted regression router.

Uses the same custom held-out split as ``train_router.py --data custom``
(test_size=0.2, random_state=42) — 720 images.

Per image, each engine is run at most once; method timings use the engines that
method would actually invoke. ``--both-variants`` scores the balanced and
minority_optimized routers from that same OCR pass.

Checkpoints every ``--checkpoint-every`` images and supports ``--resume`` /
``--max-images-per-run`` (exit 42) for long runs.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.cer import calculate_cer  # noqa: E402
from evaluation.wer import calculate_wer  # noqa: E402
from features.image_features import extract_features  # noqa: E402
from fusion.voting import majority_vote  # noqa: E402
from models.paddle import run_paddle  # noqa: E402
from models.tesseract import run_tesseract  # noqa: E402
from models.trocr import run_trocr  # noqa: E402
from router.router import (  # noqa: E402
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_VARIANT,
    ENGINE_NAMES,
    FEATURE_COLS,
    MODEL_VARIANTS,
    fuse_outputs,
    load_router,
    resolve_model_path,
    select_engines,
)
from router.train_router import (  # noqa: E402
    CUSTOM_CSV,
    TARGET_COLS,
    load_clean_dataframe,
)

CUSTOM_PATHS = Path(str(CUSTOM_CSV) + ".paths")
CUSTOM_GT = ROOT / "datasets" / "custom" / "ground_truth.csv"
CUSTOM_IMAGES = ROOT / "datasets" / "custom"
DETAIL_CSV = ROOT / "results" / "final_comparison_detail.csv"
DETAIL_BOTH_CSV = ROOT / "results" / "final_comparison_detail_both.csv"
SUMMARY_CSV = ROOT / "results" / "final_comparison.csv"
SUMMARY_BALANCED_CSV = ROOT / "results" / "final_comparison_balanced.csv"
SUMMARY_MINORITY_CSV = ROOT / "results" / "final_comparison_minority_optimized.csv"

BASE_METHODS = [
    "Tesseract-only",
    "Paddle-only",
    "TrOCR-only",
    "Run-all+majority-vote",
]
# Back-compat label used by the original Section 13 table / make_paper_plots.
LEGACY_ROUTER_METHOD = "Regression router (weighted)"


def router_method_label(variant: str) -> str:
    return f"Regression router ({variant})"


def methods_for(variants: list[str]) -> list[str]:
    return BASE_METHODS + [router_method_label(v) for v in variants]

ENGINE_RUNNERS: dict[str, Callable[[str], dict]] = {
    "tesseract": run_tesseract,
    "paddle": run_paddle,
    "trocr": run_trocr,
}


def _resolve_image(rel_path: str) -> Path:
    rel = rel_path.replace("\\", "/").lstrip("/")
    for c in (CUSTOM_IMAGES / rel, CUSTOM_IMAGES / Path(rel).name, ROOT / rel):
        if c.is_file():
            return c
    raise FileNotFoundError(f"Image not found: {rel_path}")


def _load_gt_map() -> dict[str, str]:
    gt = pd.read_csv(CUSTOM_GT)
    out: dict[str, str] = {}
    for _, row in gt.iterrows():
        key = str(row["image_path"]).replace("\\", "/")
        out[key] = str(row["text"])
        out[Path(key).name] = str(row["text"])
    return out


def load_custom_test_split(
    test_size: float = 0.2,
    random_state: int = 42,
    min_rows: int = 30,
) -> pd.DataFrame:
    """Same split as ``train_router.py --data custom`` (features + paths)."""
    if not CUSTOM_CSV.is_file():
        raise FileNotFoundError(CUSTOM_CSV)
    if not CUSTOM_PATHS.is_file():
        raise FileNotFoundError(CUSTOM_PATHS)

    raw = pd.read_csv(CUSTOM_CSV)
    paths = [
        ln.strip()
        for ln in CUSTOM_PATHS.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(paths) != len(raw):
        raise ValueError(f"paths ({len(paths)}) != CSV rows ({len(raw)})")

    raw = raw.copy()
    raw["image_rel"] = paths
    before = len(raw)
    raw = raw.dropna(subset=TARGET_COLS).reset_index(drop=True)
    after = len(raw)
    print(
        f"Loaded {before} custom rows; {after} remain after dropping CER NaNs"
    )
    if after < min_rows:
        raise SystemExit(f"ERROR: only {after} clean rows (need >= {min_rows})")

    raw["source"] = "custom"
    X = raw[FEATURE_COLS].to_numpy(dtype=float)
    y = raw[TARGET_COLS].to_numpy(dtype=float)
    indices = np.arange(len(raw))
    _, _, _, _, _, idx_test = train_test_split(
        X,
        y,
        indices,
        test_size=test_size,
        random_state=random_state,
    )
    # Verify feature matrix matches train_router's custom load order.
    ref = load_clean_dataframe(CUSTOM_CSV, min_rows, source="custom")
    if len(ref) != len(raw):
        raise ValueError(
            f"Split alignment mismatch: ref={len(ref)} raw_clean={len(raw)}"
        )
    if not np.allclose(
        ref[FEATURE_COLS].to_numpy(dtype=float),
        raw[FEATURE_COLS].to_numpy(dtype=float),
    ):
        raise ValueError("Feature rows do not match train_router custom CSV order")

    test_df = raw.iloc[idx_test].reset_index(drop=True)
    print(
        f"Custom test split: n={len(test_df)} "
        f"(test_size={test_size}, random_state={random_state})"
    )
    return test_df


def _timed_engine(name: str, image_path: str) -> tuple[dict[str, Any], float]:
    runner = ENGINE_RUNNERS[name]
    t0 = time.perf_counter()
    out = runner(image_path)
    elapsed = time.perf_counter() - t0
    return (
        {
            "engine": name,
            "text": str(out.get("text") or ""),
            "confidence": out.get("confidence"),
        },
        elapsed,
    )


def _metrics(gt: str, pred: str) -> tuple[float, float]:
    return float(calculate_cer(gt, pred)), float(calculate_wer(gt, pred))


def evaluate_one_image(
    row: pd.Series,
    payloads: dict[str, dict[str, Any]],
    gt_map: dict[str, str],
    closeness_threshold: float,
    similarity_threshold: float,
) -> list[dict[str, Any]]:
    rel = str(row["image_rel"])
    image_path = _resolve_image(rel)
    gt = gt_map.get(rel.replace("\\", "/")) or gt_map.get(image_path.name)
    if gt is None:
        raise KeyError(f"No ground truth for {rel}")

    # Run each engine once; reuse for all methods and both router variants.
    engine_out: dict[str, dict[str, Any]] = {}
    engine_time: dict[str, float] = {}
    for name in ENGINE_NAMES:
        eo, elapsed = _timed_engine(name, str(image_path))
        engine_out[name] = eo
        engine_time[name] = elapsed

    rows: list[dict[str, Any]] = []

    # Single-engine baselines
    for method, eng in (
        ("Tesseract-only", "tesseract"),
        ("Paddle-only", "paddle"),
        ("TrOCR-only", "trocr"),
    ):
        cer, wer = _metrics(gt, engine_out[eng]["text"])
        rows.append(
            {
                "image_path": rel,
                "method": method,
                "cer": cer,
                "wer": wer,
                "time_s": engine_time[eng],
                "n_engines": 1,
            }
        )

    # Run-all + majority vote
    vote_outputs = [engine_out[n] for n in ENGINE_NAMES]
    vote_text = majority_vote(vote_outputs, similarity_threshold=similarity_threshold)
    vote_cer, vote_wer = _metrics(gt, vote_text)
    rows.append(
        {
            "image_path": rel,
            "method": "Run-all+majority-vote",
            "cer": vote_cer,
            "wer": vote_wer,
            "time_s": float(sum(engine_time.values())),
            "n_engines": 3,
        }
    )

    t0 = time.perf_counter()
    feats = extract_features(str(image_path))
    feat_elapsed = time.perf_counter() - t0

    for variant, payload in payloads.items():
        t1 = time.perf_counter()
        feature_cols = list(payload.get("feature_cols") or FEATURE_COLS)
        engine_names = list(payload.get("engine_names") or ENGINE_NAMES)
        x = np.array([[float(feats[c]) for c in feature_cols]], dtype=float)
        pred = np.asarray(payload["model"].predict(x)[0], dtype=float)
        predicted_cer = {name: float(pred[i]) for i, name in enumerate(engine_names)}
        chosen = select_engines(predicted_cer, closeness_threshold=closeness_threshold)
        chosen_outputs = [engine_out[n] for n in chosen]
        text, _fuse_info = fuse_outputs(
            chosen_outputs,
            similarity_threshold=similarity_threshold,
        )
        pred_elapsed = time.perf_counter() - t1
        router_ocr_time = float(sum(engine_time[n] for n in chosen))
        router_cer, router_wer = _metrics(gt, text)
        rows.append(
            {
                "image_path": rel,
                "method": router_method_label(variant),
                "cer": router_cer,
                "wer": router_wer,
                "time_s": feat_elapsed + pred_elapsed + router_ocr_time,
                "n_engines": len(chosen),
                "chosen_engines": ",".join(chosen),
                "variant": variant,
            }
        )
    return rows


def _print_summary(detail: pd.DataFrame, methods: list[str] | None = None) -> pd.DataFrame:
    if methods is None:
        methods = list(detail["method"].dropna().unique())
    summary_rows = []
    print("\n=== Main results (custom test split) ===")
    print(
        f"{'Method':<42} {'CER':>8} {'WER':>8} {'Avg Time':>10} {'Avg #Engines':>12}"
    )
    print("-" * 84)
    for method in methods:
        g = detail[detail["method"] == method]
        if g.empty:
            continue
        cer = float(g["cer"].mean())
        wer = float(g["wer"].mean())
        t = float(g["time_s"].mean())
        n = float(g["n_engines"].mean())
        summary_rows.append(
            {
                "Method": method,
                "CER": cer,
                "WER": wer,
                "Avg Time": t,
                "Avg #Engines": n,
            }
        )
        print(f"{method:<42} {cer:8.4f} {wer:8.4f} {t:10.3f}s {n:12.2f}")
    return pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Final method comparison on custom held-out test set."
    )
    parser.add_argument(
        "--model-variant",
        choices=sorted(MODEL_VARIANTS),
        default=DEFAULT_VARIANT,
        help='Router variant (default: "balanced"). Ignored with --both-variants or --model.',
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Explicit joblib path (overrides --model-variant).",
    )
    parser.add_argument(
        "--both-variants",
        action="store_true",
        help=(
            "Score balanced and minority_optimized from one OCR pass. Writes "
            "final_comparison_balanced.csv and final_comparison_minority_optimized.csv."
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--closeness-threshold", type=float, default=0.05)
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
    )
    parser.add_argument("--detail-csv", type=Path, default=None)
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument(
        "--max-images-per-run",
        type=int,
        default=None,
        help="Process at most N new images then exit 42 (for restart wrappers).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip image_paths already present in the detail CSV.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap test images.")
    args = parser.parse_args()

    if args.both_variants and args.model is not None:
        raise SystemExit("ERROR: --both-variants cannot be combined with --model")

    if args.both_variants:
        variants = ["balanced", "minority_optimized"]
    elif args.model is not None:
        variants = ["custom"]
    else:
        variants = [args.model_variant]

    if args.detail_csv is None:
        args.detail_csv = DETAIL_BOTH_CSV if args.both_variants else DETAIL_CSV
    if args.summary_csv is None:
        args.summary_csv = SUMMARY_CSV

    test_df = load_custom_test_split(args.test_size, args.random_state)
    if args.limit is not None:
        test_df = test_df.head(args.limit).copy()
        print(f"Limited to first {len(test_df)} test images")

    done: set[str] = set()
    existing: list[dict[str, Any]] = []
    if args.resume and args.detail_csv.is_file():
        prev = pd.read_csv(args.detail_csv)
        done = set(prev["image_path"].astype(str).unique())
        existing = prev.to_dict(orient="records")
        print(f"Resume: {len(done)} images already in {args.detail_csv.name}")

    pending = test_df[~test_df["image_rel"].astype(str).isin(done)].copy()
    print(f"Pending images: {len(pending)}")

    if args.max_images_per_run is not None:
        pending = pending.head(args.max_images_per_run).copy()
        print(f"This run will process up to {len(pending)} (--max-images-per-run)")

    payloads: dict[str, dict[str, Any]] = {}
    if args.model is not None:
        payloads["custom"] = load_router(args.model)
        print(f"Loaded router: {args.model}")
        method_names = BASE_METHODS + [LEGACY_ROUTER_METHOD]
    else:
        for variant in variants:
            path = resolve_model_path(variant=variant)
            payloads[variant] = load_router(path)
            print(f"Loaded router: {path} (variant={variant})")
        method_names = methods_for(variants)

    gt_map = _load_gt_map()
    args.detail_csv.parent.mkdir(parents=True, exist_ok=True)

    new_rows: list[dict[str, Any]] = []
    processed = 0
    for _, row in tqdm(pending.iterrows(), total=len(pending), desc="final-compare"):
        try:
            recs = evaluate_one_image(
                row,
                payloads=payloads,
                gt_map=gt_map,
                closeness_threshold=args.closeness_threshold,
                similarity_threshold=args.similarity_threshold,
            )
            if args.model is not None:
                for rec in recs:
                    if rec.get("method") == router_method_label("custom"):
                        rec["method"] = LEGACY_ROUTER_METHOD
            new_rows.extend(recs)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {row['image_rel']}: {type(exc).__name__}: {exc}")
            for method in method_names:
                new_rows.append(
                    {
                        "image_path": str(row["image_rel"]),
                        "method": method,
                        "cer": float("nan"),
                        "wer": float("nan"),
                        "time_s": float("nan"),
                        "n_engines": float("nan"),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        processed += 1

        if processed % max(1, args.checkpoint_every) == 0:
            all_rows = existing + new_rows
            pd.DataFrame(all_rows).to_csv(args.detail_csv, index=False)
            print(f"  checkpoint: {len(set(r['image_path'] for r in all_rows))} images")

        # Soft memory hygiene (TrOCR / Paddle on long runs)
        if processed % 25 == 0:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    all_rows = existing + new_rows
    detail = pd.DataFrame(all_rows)
    detail.to_csv(args.detail_csv, index=False)

    # Summary over successfully scored rows only
    ok = detail[np.isfinite(detail["cer"].to_numpy(dtype=float))].copy()
    n_images = ok["image_path"].nunique() if not ok.empty else 0
    print(f"\nDetail saved: {args.detail_csv} ({n_images} images with finite CER)")

    if args.both_variants:
        print("\n--- balanced (headline / Section 13) ---")
        summary_bal = _print_summary(ok, methods_for(["balanced"]))
        summary_bal.to_csv(SUMMARY_BALANCED_CSV, index=False)
        headline = summary_bal.copy()
        headline["Method"] = headline["Method"].replace(
            {router_method_label("balanced"): LEGACY_ROUTER_METHOD}
        )
        headline.to_csv(args.summary_csv, index=False)
        print(f"Summary saved: {SUMMARY_BALANCED_CSV}")
        print(f"Headline copy: {args.summary_csv}")
        print("\n--- minority_optimized ---")
        summary_min = _print_summary(ok, methods_for(["minority_optimized"]))
        summary_min.to_csv(SUMMARY_MINORITY_CSV, index=False)
        print(f"Summary saved: {SUMMARY_MINORITY_CSV}")
    else:
        summary = _print_summary(ok, method_names)
        if args.model is None and variants == ["balanced"]:
            summary["Method"] = summary["Method"].replace(
                {router_method_label("balanced"): LEGACY_ROUTER_METHOD}
            )
            summary.to_csv(SUMMARY_BALANCED_CSV, index=False)
            print(f"Summary saved: {SUMMARY_BALANCED_CSV}")
        elif args.model is None and variants == ["minority_optimized"]:
            summary["Method"] = summary["Method"].replace(
                {router_method_label("minority_optimized"): LEGACY_ROUTER_METHOD}
            )
            summary.to_csv(SUMMARY_MINORITY_CSV, index=False)
            print(f"Summary saved: {SUMMARY_MINORITY_CSV}")
        summary.to_csv(args.summary_csv, index=False)
        print(f"Summary saved: {args.summary_csv}")

    # Exit 42 if more work remains (for run_until_done-style wrappers)
    done_now = set(detail["image_path"].astype(str).unique())
    still = [p for p in test_df["image_rel"].astype(str) if p not in done_now]
    if still and args.max_images_per_run is not None:
        print(f"Remaining images: {len(still)} — exit 42 for restart")
        raise SystemExit(42)


if __name__ == "__main__":
    main()
