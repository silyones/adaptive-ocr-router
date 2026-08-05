"""Build router training CSV: image features + per-engine CER labels.

Long-run safety: --resume (skip done image_paths via sidecar), checkpoints with
ETA, per-engine try/except → build_errors.log, and --engines selection.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.cer import calculate_cer  # noqa: E402
from features.image_features import extract_features  # noqa: E402
from models.paddle import run_paddle  # noqa: E402
from models.tesseract import run_tesseract  # noqa: E402
from models.trocr import run_trocr  # noqa: E402

IAM_DIR = ROOT / "datasets" / "IAM"
GROUND_TRUTH_CSV = IAM_DIR / "ground_truth.csv"
DEFAULT_OUTPUT = ROOT / "router" / "router_training_data.csv"
DEFAULT_ERROR_LOG = ROOT / "router" / "build_errors.log"

FEATURE_KEYS = (
    "blur",
    "contrast",
    "noise",
    "skew",
    "stroke_density",
    "illumination",
)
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


def _resolve_image_path(relative_path: str) -> Path:
    path = IAM_DIR / relative_path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _parse_engines(raw: str) -> list[str]:
    engines = [e.strip().lower() for e in raw.split(",") if e.strip()]
    if not engines:
        raise ValueError("--engines must list at least one engine")
    unknown = sorted(set(engines) - set(ENGINE_RUNNERS))
    if unknown:
        raise ValueError(f"Unknown engines: {unknown}. Choose from {sorted(ENGINE_RUNNERS)}")
    # Preserve canonical order for stable summary output.
    return [e for e in DEFAULT_ENGINES if e in engines]


def _log_error(error_log: Path, image_rel: str, engine: str, exc: BaseException) -> None:
    error_log.parent.mkdir(parents=True, exist_ok=True)
    with error_log.open("a", encoding="utf-8") as f:
        f.write(f"\n---\nimage_path={image_rel}\nengine={engine}\nerror={exc!r}\n")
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


def _load_done_paths(output_path: Path) -> set[str]:
    """Paths already completed (sidecar). CSV schema stays feature/CER-only."""
    sidecar = _paths_sidecar(output_path)
    done: set[str] = set()
    if sidecar.exists():
        for line in sidecar.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                done.add(line)
        return done

    # Legacy fallback: only row count (no path identity).
    if output_path.exists():
        try:
            n = len(pd.read_csv(output_path))
            print(
                f"[warn] No {sidecar.name}; cannot skip by image_path. "
                f"Found {n} CSV rows — use a fresh run or keep the .paths sidecar."
            )
        except Exception:  # noqa: BLE001
            pass
    return done


def _append_checkpoint(
    output_path: Path,
    rows: list[dict],
    image_rels: list[str],
    *,
    write_header: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = _paths_sidecar(output_path)

    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in COLUMNS})

    with sidecar.open("a", encoding="utf-8") as f:
        for rel in image_rels:
            f.write(rel + "\n")


def _format_duration(seconds: float) -> str:
    return str(timedelta(seconds=int(max(0, seconds))))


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

    cer_cols = [CER_COLUMNS[e] for e in engines if CER_COLUMNS[e] in df.columns]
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

        # Lowest CER among engines that have a finite score on that row.
        available = [CER_COLUMNS[e] for e in engines if CER_COLUMNS[e] in df.columns]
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
    output_path: Path = DEFAULT_OUTPUT,
    checkpoint_every: int = 50,
    resume: bool = False,
    engines: list[str] | None = None,
    error_log: Path = DEFAULT_ERROR_LOG,
) -> Path:
    engines = list(engines) if engines else list(DEFAULT_ENGINES)

    if not GROUND_TRUTH_CSV.exists():
        raise FileNotFoundError(
            f"Missing {GROUND_TRUTH_CSV}. Run: uv run python datasets/IAM/load_iam.py"
        )

    gt = pd.read_csv(GROUND_TRUTH_CSV)
    if limit is not None:
        gt = gt.head(limit)

    if resume:
        done_paths = _load_done_paths(output_path)
        before = len(gt)
        gt = gt[~gt["image_path"].astype(str).isin(done_paths)].reset_index(drop=True)
        print(
            f"Resume: skipping {before - len(gt)} already-done image_paths "
            f"({len(done_paths)} recorded in {_paths_sidecar(output_path).name})"
        )
        write_header = not output_path.exists() or output_path.stat().st_size == 0
    else:
        # Fresh run: replace outputs so we don't mix schemas/jobs.
        if output_path.exists():
            output_path.unlink()
        sidecar = _paths_sidecar(output_path)
        if sidecar.exists():
            sidecar.unlink()
        write_header = True
        print(f"Fresh run with engines={engines}")

    if gt.empty:
        print("Nothing left to process.")
        _print_summary(output_path, engines)
        return output_path

    pending_rows: list[dict] = []
    pending_paths: list[str] = []
    completed_this_run = 0
    t0 = time.perf_counter()
    total = len(gt)

    for _, row in tqdm(gt.iterrows(), total=total, desc="Building router dataset"):
        image_rel = str(row["image_path"])
        image_path = _resolve_image_path(image_rel)
        ground_truth = str(row["text"])

        features = extract_features(str(image_path))
        record = {key: float(features[key]) for key in FEATURE_KEYS}

        for name, cer_col in CER_COLUMNS.items():
            if name in engines:
                record[cer_col] = _safe_cer(
                    name,
                    image_rel,
                    image_path,
                    ground_truth,
                    ENGINE_RUNNERS[name],
                    error_log,
                )
            else:
                record[cer_col] = math.nan

        pending_rows.append(record)
        pending_paths.append(image_rel)

        if len(pending_rows) >= checkpoint_every:
            _append_checkpoint(
                output_path,
                pending_rows,
                pending_paths,
                write_header=write_header,
            )
            write_header = False
            completed_this_run += len(pending_rows)
            pending_rows.clear()
            pending_paths.clear()

            elapsed = time.perf_counter() - t0
            rate = completed_this_run / elapsed if elapsed > 0 else 0.0
            remaining = total - completed_this_run
            eta = remaining / rate if rate > 0 else float("inf")
            print(
                f"[checkpoint] wrote {completed_this_run}/{total} this run | "
                f"elapsed={_format_duration(elapsed)} | "
                f"ETA={_format_duration(eta) if math.isfinite(eta) else 'n/a'}"
            )

    if pending_rows:
        _append_checkpoint(
            output_path,
            pending_rows,
            pending_paths,
            write_header=write_header,
        )
        completed_this_run += len(pending_rows)

    elapsed = time.perf_counter() - t0
    print(
        f"Wrote training rows to {output_path} "
        f"(+{completed_this_run} this run, elapsed={_format_duration(elapsed)})"
    )
    _print_summary(output_path, engines)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build router training data (features + CER labels)."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N images (useful for smoke tests on the 4050).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
        help="Flush/append to CSV every N rows (default: 50).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip image_paths already recorded in the .paths sidecar "
            "(continues an interrupted run)."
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
        default=DEFAULT_ERROR_LOG,
        help=f"Failure log path (default: {DEFAULT_ERROR_LOG})",
    )
    args = parser.parse_args()

    build_router_dataset(
        limit=args.limit,
        output_path=args.output,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        engines=_parse_engines(args.engines),
        error_log=args.error_log,
    )


if __name__ == "__main__":
    main()
