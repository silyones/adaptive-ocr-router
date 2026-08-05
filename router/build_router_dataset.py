"""Build router training CSV: image features + per-engine CER labels.

Runs Tesseract, PaddleOCR, and TrOCR (EasyOCR skipped to save GPU time).
Checkpoints every 50 rows so crashes can resume.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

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

FEATURE_KEYS = (
    "blur",
    "contrast",
    "noise",
    "skew",
    "stroke_density",
    "illumination",
)
COLUMNS = [
    *FEATURE_KEYS,
    "CER_tesseract",
    "CER_paddle",
    "CER_trocr",
]


def _resolve_image_path(relative_path: str) -> Path:
    path = IAM_DIR / relative_path
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _safe_cer(engine_name: str, image_path: Path, ground_truth: str, run_fn) -> float:
    try:
        result = run_fn(str(image_path))
        prediction = result.get("text") or ""
        return float(calculate_cer(ground_truth, prediction))
    except Exception as exc:  # noqa: BLE001 — keep dataset build going
        print(f"[warn] {engine_name} failed on {image_path.name}: {exc}")
        return 1.0


def _load_done_count(output_path: Path) -> int:
    if not output_path.exists():
        return 0
    try:
        return len(pd.read_csv(output_path))
    except Exception:  # noqa: BLE001
        return 0


def _append_rows(output_path: Path, rows: list[dict], write_header: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def build_router_dataset(
    *,
    limit: int | None = None,
    output_path: Path = DEFAULT_OUTPUT,
    checkpoint_every: int = 50,
) -> Path:
    if not GROUND_TRUTH_CSV.exists():
        raise FileNotFoundError(
            f"Missing {GROUND_TRUTH_CSV}. Run: uv run python datasets/IAM/load_iam.py"
        )

    gt = pd.read_csv(GROUND_TRUTH_CSV)
    if limit is not None:
        gt = gt.head(limit)

    done = _load_done_count(output_path)
    if done > 0:
        print(f"Resuming from checkpoint: {done} rows already in {output_path}")
        gt = gt.iloc[done:].reset_index(drop=True)

    if gt.empty:
        print("Nothing left to process.")
        return output_path

    pending: list[dict] = []
    write_header = done == 0 or not output_path.exists()

    for _, row in tqdm(gt.iterrows(), total=len(gt), desc="Building router dataset"):
        image_path = _resolve_image_path(str(row["image_path"]))
        ground_truth = str(row["text"])

        features = extract_features(str(image_path))
        record = {key: float(features[key]) for key in FEATURE_KEYS}
        record["CER_tesseract"] = _safe_cer(
            "tesseract", image_path, ground_truth, run_tesseract
        )
        record["CER_paddle"] = _safe_cer("paddle", image_path, ground_truth, run_paddle)
        record["CER_trocr"] = _safe_cer("trocr", image_path, ground_truth, run_trocr)

        pending.append(record)

        if len(pending) >= checkpoint_every:
            _append_rows(output_path, pending, write_header=write_header)
            write_header = False
            pending.clear()

    if pending:
        _append_rows(output_path, pending, write_header=write_header)

    print(f"Wrote training rows to {output_path}")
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
    args = parser.parse_args()

    build_router_dataset(
        limit=args.limit,
        output_path=args.output,
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
