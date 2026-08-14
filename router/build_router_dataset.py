"""Build router training CSV: image features + per-engine CER labels.

Resume is per-engine-aware: existing rows are updated in place to fill NaN
CER columns for engines listed in --engines (e.g. backfill trocr later).

Long unattended runs on memory-constrained machines should use
--max-images-per-run (default 300) plus router/run_until_done.py so each
subprocess stays short-lived and the OS can reclaim fragmented RAM.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.cer import calculate_cer  # noqa: E402
from features.image_features import FEATURE_KEYS, extract_features  # noqa: E402
from models.paddle import run_paddle  # noqa: E402
from models.tesseract import run_tesseract  # noqa: E402
from models.trocr import run_trocr  # noqa: E402

IAM_DIR = ROOT / "datasets" / "IAM"
CUSTOM_DIR = ROOT / "datasets" / "custom"
DATASETS = {
    "iam": {
        "dir": IAM_DIR,
        "gt": IAM_DIR / "ground_truth.csv",
        "default_output": ROOT / "router" / "router_training_data.csv",
        "default_error_log": ROOT / "router" / "build_errors.log",
        "setup_hint": "uv run python datasets/IAM/load_iam.py",
    },
    "custom": {
        "dir": CUSTOM_DIR,
        "gt": CUSTOM_DIR / "ground_truth.csv",
        "default_output": ROOT / "router" / "router_training_data_custom.csv",
        "default_error_log": ROOT / "router" / "build_errors_custom.log",
        "setup_hint": "uv run python datasets/custom/augment_iam.py --source-limit 300",
    },
}
DEFAULT_DATASET = "iam"
DEFAULT_OUTPUT = DATASETS[DEFAULT_DATASET]["default_output"]
DEFAULT_ERROR_LOG = DATASETS[DEFAULT_DATASET]["default_error_log"]

# Exit code that tells run_until_done.py to relaunch a fresh process.
RESTART_EXIT_CODE = 42

CER_COLUMNS = {
    "tesseract": "CER_tesseract",
    "paddle": "CER_paddle",
    "trocr": "CER_trocr",
}
COLUMNS = [*FEATURE_KEYS, *CER_COLUMNS.values()]

ENGINE_RUNNERS = {
    "tesseract": run_tesseract,
    "paddle": run_paddle,
    "trocr": run_trocr,
}
DEFAULT_ENGINES = ("tesseract", "paddle", "trocr")


def _paths_sidecar(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".paths")


def _clear_output_store(output_path: Path) -> None:
    """Delete training CSV and known sidecar/checkpoint files for a fresh build."""
    sidecar = _paths_sidecar(output_path)
    candidates = [
        output_path,
        sidecar,
        output_path.with_suffix(output_path.suffix + ".checkpoint"),
        output_path.with_name(output_path.name + ".checkpoint"),
        output_path.with_suffix(".checkpoint"),
    ]
    removed: list[str] = []
    for path in candidates:
        if path.exists():
            path.unlink()
            removed.append(path.name)
    if removed:
        print(f"[force] cleared output artifacts: {', '.join(removed)}")
    else:
        print(f"[force] no existing output at {output_path.name} to clear")


def _resolve_image_path(relative_path: str, dataset_dir: Path) -> Path:
    path = dataset_dir / relative_path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _parse_dataset(raw: str) -> str:
    name = raw.strip().lower()
    if name not in DATASETS:
        raise ValueError(f"--dataset must be one of {sorted(DATASETS)}, got {raw!r}")
    return name


def _parse_engines(raw: str) -> list[str]:
    engines = [e.strip().lower() for e in raw.split(",") if e.strip()]
    if not engines:
        raise ValueError("--engines must list at least one engine")
    unknown = sorted(set(engines) - set(ENGINE_RUNNERS))
    if unknown:
        raise ValueError(f"Unknown engines: {unknown}. Choose from {sorted(ENGINE_RUNNERS)}")
    return [e for e in DEFAULT_ENGINES if e in engines]


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        return bool(pd.isna(value))
    except Exception:  # noqa: BLE001
        return False


def _rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:  # noqa: BLE001
        return None


def _format_rss() -> str:
    rss = _rss_mb()
    return f"{rss:.1f} MB" if rss is not None else "n/a"


def _cleanup_memory() -> None:
    """Ask Python/CUDA to reclaim memory after each image."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _log_error(error_log: Path, image_rel: str, engine: str, exc: BaseException) -> None:
    error_log.parent.mkdir(parents=True, exist_ok=True)
    with error_log.open("a", encoding="utf-8") as f:
        f.write(f"\n---\nimage_path={image_rel}\nengine={engine}\nerror={exc!r}\n")
        f.write(traceback.format_exc())


def _log_image_error(error_log: Path, image_rel: str, exc: BaseException) -> None:
    error_log.parent.mkdir(parents=True, exist_ok=True)
    with error_log.open("a", encoding="utf-8") as f:
        f.write(f"\n---\nimage_path={image_rel}\nstage=per_image\nerror={exc!r}\n")
        f.write(traceback.format_exc())


def _safe_cer(
    engine_name: str,
    image_rel: str,
    image_path: Path,
    ground_truth: str,
    run_fn,
    error_log: Path,
) -> float:
    try:
        result = run_fn(str(image_path))
        prediction = result.get("text") or ""
        return float(calculate_cer(ground_truth, prediction))
    except Exception as exc:  # noqa: BLE001 — keep dataset build going
        print(f"[warn] {engine_name} failed on {image_rel}: {exc}")
        _log_error(error_log, image_rel, engine_name, exc)
        return 1.0


def _empty_record() -> dict:
    record = {key: math.nan for key in FEATURE_KEYS}
    for col in CER_COLUMNS.values():
        record[col] = math.nan
    return record


def _load_store(output_path: Path) -> tuple[dict[str, dict], list[str]]:
    """Load existing rows keyed by image_path (sidecar aligns 1:1 with CSV rows)."""
    sidecar = _paths_sidecar(output_path)
    records: dict[str, dict] = {}
    order: list[str] = []

    if not output_path.exists() or not sidecar.exists():
        if output_path.exists() and not sidecar.exists():
            print(
                f"[warn] Missing {sidecar.name}; cannot map rows to image_paths. "
                "Starting with an empty in-memory store for resume updates."
            )
        return records, order

    df = pd.read_csv(output_path)
    paths = [
        line.strip()
        for line in sidecar.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(paths) != len(df):
        print(
            f"[warn] CSV rows ({len(df)}) != paths ({len(paths)}); "
            f"using min length={min(len(df), len(paths))}"
        )
    n = min(len(df), len(paths))
    for i in range(n):
        image_rel = paths[i]
        row = df.iloc[i]
        record = _empty_record()
        for key in FEATURE_KEYS:
            record[key] = float(row[key]) if key in row and not _is_missing(row[key]) else math.nan
        for col in CER_COLUMNS.values():
            if col in row and not _is_missing(row[col]):
                record[col] = float(row[col])
            else:
                record[col] = math.nan
        records[image_rel] = record
        order.append(image_rel)
    return records, order


def _write_store(output_path: Path, records: dict[str, dict], order: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = _paths_sidecar(output_path)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for image_rel in order:
            row = records[image_rel]
            writer.writerow({col: row.get(col, math.nan) for col in COLUMNS})
    sidecar.write_text("\n".join(order) + ("\n" if order else ""), encoding="utf-8")


def _format_duration(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))


def _missing_engines(record: dict, engines: list[str]) -> list[str]:
    missing: list[str] = []
    for engine in engines:
        col = CER_COLUMNS[engine]
        if _is_missing(record.get(col)):
            missing.append(engine)
    return missing


def _missing_features(record: dict) -> list[str]:
    """Feature columns that are absent or NaN (e.g. after adding new FEATURE_KEYS)."""
    return [key for key in FEATURE_KEYS if _is_missing(record.get(key))]


def _print_summary(output_path: Path, engines: list[str]) -> None:
    if not output_path.exists():
        print("No output CSV to summarize.")
        return

    df = pd.read_csv(output_path)
    if df.empty:
        print("Output CSV is empty.")
        return

    print("\n=== Summary stats ===")
    print(f"rows: {len(df)}")

    for engine in engines:
        col = CER_COLUMNS[engine]
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            print(f"{engine}: no scores")
            continue

        mean_cer = float(series.mean())
        pct_zero = float((series == 0.0).mean() * 100.0)

        available = [CER_COLUMNS[e] for e in DEFAULT_ENGINES if CER_COLUMNS[e] in df.columns]
        sub = df[available].apply(pd.to_numeric, errors="coerce")
        winners = sub.idxmin(axis=1, skipna=True)
        pct_best = float((winners == col).mean() * 100.0)

        print(
            f"{engine}: mean_CER={mean_cer:.4f} | "
            f"CER==0: {pct_zero:.1f}% | "
            f"lowest_CER_share: {pct_best:.1f}%"
        )


def build_router_dataset(
    *,
    limit: int | None = None,
    output_path: Path | None = None,
    checkpoint_every: int = 50,
    resume: bool = False,
    force: bool = False,
    engines: list[str] | None = None,
    error_log: Path | None = None,
    max_images_per_run: int = 300,
    dataset: str = DEFAULT_DATASET,
    features_only: bool = False,
) -> int:
    """Build/update the training CSV. Returns 0 when done, or RESTART_EXIT_CODE."""
    dataset = _parse_dataset(dataset)
    ds = DATASETS[dataset]
    dataset_dir: Path = ds["dir"]
    ground_truth_csv: Path = ds["gt"]
    if output_path is None:
        output_path = ds["default_output"]
    if error_log is None:
        error_log = ds["default_error_log"]

    engines = list(engines) if engines else list(DEFAULT_ENGINES)
    if features_only:
        engines = []  # never run OCR in features-only backfill
    if max_images_per_run < 1:
        raise ValueError("--max-images-per-run must be >= 1")
    if force and resume:
        print("[warn] --force and --resume both set; --force wins (starting fresh)")
        resume = False

    if not ground_truth_csv.exists():
        raise FileNotFoundError(
            f"Missing {ground_truth_csv}. Run: {ds['setup_hint']}"
        )

    gt = pd.read_csv(ground_truth_csv)
    if limit is not None:
        gt = gt.head(limit)

    print(f"Dataset={dataset} | gt={ground_truth_csv} | output={output_path}")
    if features_only:
        print("Mode: --features-only (fill missing feature columns; skip OCR)")

    if force or not resume:
        if features_only:
            raise SystemExit(
                "--features-only requires --resume against an existing CSV "
                "(it only backfills features, never starts a fresh OCR build)."
            )
        _clear_output_store(output_path)
        records, order = {}, []
        print(f"Fresh run with engines={engines}")
    else:
        records, order = _load_store(output_path)
        print(
            f"Resume: loaded {len(order)} existing rows from {output_path.name} "
            f"(per-engine + missing-feature backfill enabled)"
        )

    # Build worklist: new rows, missing engines, and/or missing feature columns.
    # Tuple: (image_rel, ground_truth, needed_engines, need_features, is_new)
    work: list[tuple[str, str, list[str], bool, bool]] = []
    skipped = 0
    for _, row in gt.iterrows():
        image_rel = str(row["image_path"])
        ground_truth = str(row["text"])
        if image_rel not in records:
            if features_only:
                # Features-only never creates rows that need OCR labels from scratch.
                skipped += 1
                continue
            work.append((image_rel, ground_truth, list(engines), True, True))
        else:
            need_feats = bool(_missing_features(records[image_rel]))
            missing = _missing_engines(records[image_rel], engines) if engines else []
            if need_feats or missing:
                work.append((image_rel, ground_truth, missing, need_feats, False))
            else:
                skipped += 1

    print(
        f"Plan: {len(work)} images to process "
        f"({sum(1 for *_, is_new in work if is_new)} new, "
        f"{sum(1 for *_, is_new in work if not is_new)} backfill), "
        f"{skipped} already complete | "
        f"max_images_per_run={max_images_per_run} | RSS={_format_rss()}"
    )

    if not work:
        print("Nothing left to process.")
        _print_summary(output_path, list(DEFAULT_ENGINES))
        return 0

    completed_this_run = 0
    t0 = time.perf_counter()
    total = len(work)

    for image_rel, ground_truth, needed_engines, need_features, is_new in tqdm(
        work, total=total, desc="Building router dataset"
    ):
        features = None
        try:
            image_path = _resolve_image_path(image_rel, dataset_dir)

            if is_new:
                record = _empty_record()
                features = extract_features(str(image_path))
                for key in FEATURE_KEYS:
                    record[key] = float(features[key])
                records[image_rel] = record
                order.append(image_rel)
            else:
                record = records[image_rel]
                if need_features:
                    features = extract_features(str(image_path))
                    for key in FEATURE_KEYS:
                        record[key] = float(features[key])

            for name in needed_engines:
                record[CER_COLUMNS[name]] = _safe_cer(
                    name,
                    image_rel,
                    image_path,
                    ground_truth,
                    ENGINE_RUNNERS[name],
                    error_log,
                )
        except (MemoryError, Exception) as exc:  # noqa: BLE001 — never crash the run
            print(f"[warn] per-image failure on {image_rel}: {exc}")
            _log_image_error(error_log, image_rel, exc)
        finally:
            if features is not None:
                del features
            _cleanup_memory()

        completed_this_run += 1
        hit_batch_limit = completed_this_run >= max_images_per_run
        hit_checkpoint = (
            completed_this_run % checkpoint_every == 0
            or completed_this_run == total
            or hit_batch_limit
        )

        if hit_checkpoint:
            _write_store(output_path, records, order)
            elapsed = time.perf_counter() - t0
            rate = completed_this_run / elapsed if elapsed > 0 else 0.0
            remaining = total - completed_this_run
            eta = remaining / rate if rate > 0 else float("inf")
            print(
                f"[checkpoint] processed {completed_this_run}/{total} this run | "
                f"elapsed={_format_duration(elapsed)} | "
                f"ETA={_format_duration(eta) if math.isfinite(eta) else 'n/a'} | "
                f"RSS={_format_rss()} | total_rows={len(order)}"
            )

        if hit_batch_limit and completed_this_run < total:
            print(
                f"\n*** RESTART ME *** reached --max-images-per-run={max_images_per_run}. "
                f"Checkpointed {len(order)} rows to {output_path}. "
                f"Relaunch with --resume (or use router/run_until_done.py). "
                f"exit_code={RESTART_EXIT_CODE} | RSS={_format_rss()}\n"
            )
            return RESTART_EXIT_CODE

    elapsed = time.perf_counter() - t0
    print(
        f"Wrote training rows to {output_path} "
        f"(touched {completed_this_run} images this run, "
        f"elapsed={_format_duration(elapsed)}, total_rows={len(order)}, "
        f"RSS={_format_rss()})"
    )
    _print_summary(output_path, list(DEFAULT_ENGINES))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build router training data (features + CER labels)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DEFAULT_DATASET,
        choices=sorted(DATASETS),
        help='Which ground-truth set to use: "iam" or "custom" (default: iam).',
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N images from ground_truth.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default depends on --dataset).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Rewrite CSV/sidecar every N processed images (default: 50).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Update existing rows in place: only run --engines whose CER "
            "cell is still NaN; skip images already complete for those engines."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Delete this dataset's output CSV/sidecar before starting "
            "(use after regenerating source images so --resume cannot keep stale rows)."
        ),
    )
    parser.add_argument(
        "--engines",
        type=str,
        default="tesseract,paddle,trocr",
        help='Comma-separated engines to run (default: "tesseract,paddle,trocr").',
    )
    parser.add_argument(
        "--error-log",
        type=Path,
        default=None,
        help="Failure log path (default depends on --dataset).",
    )
    parser.add_argument(
        "--max-images-per-run",
        type=int,
        default=300,
        help=(
            "Stop cleanly after this many images in the current process "
            f"(default: 300; exit code {RESTART_EXIT_CODE} means relaunch with --resume)."
        ),
    )
    parser.add_argument(
        "--features-only",
        action="store_true",
        help=(
            "With --resume: backfill missing feature columns (e.g. newly added layout "
            "features) without re-running OCR engines."
        ),
    )
    args = parser.parse_args()

    code = build_router_dataset(
        limit=args.limit,
        output_path=args.output,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        force=args.force,
        engines=_parse_engines(args.engines),
        error_log=args.error_log,
        max_images_per_run=args.max_images_per_run,
        dataset=args.dataset,
        features_only=args.features_only,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
