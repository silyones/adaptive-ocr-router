"""Debug TrOCR predictions vs IAM ground truth and CER.

Confirms whether CER_trocr == 0.0 in router_training_data.csv is real
or a wiring bug in build_router_dataset.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jiwer
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.cer import calculate_cer  # noqa: E402
from models.trocr import run_trocr  # noqa: E402

IAM_DIR = ROOT / "datasets" / "IAM"
GROUND_TRUTH_CSV = IAM_DIR / "ground_truth.csv"
N_SAMPLES = 3


def main() -> None:
    if not GROUND_TRUTH_CSV.exists():
        raise SystemExit(f"Missing {GROUND_TRUTH_CSV}")

    gt = pd.read_csv(GROUND_TRUTH_CSV).head(N_SAMPLES)

    print(f"Debugging TrOCR CER on first {len(gt)} rows from {GROUND_TRUTH_CSV.name}\n")

    for i, row in gt.iterrows():
        rel = str(row["image_path"])
        ground_truth = str(row["text"])
        image_path = IAM_DIR / rel
        if not image_path.exists():
            raise SystemExit(f"Missing image: {image_path}")

        result = run_trocr(str(image_path))
        prediction = result.get("text") or ""

        wrapper_cer = calculate_cer(ground_truth, prediction)
        raw_jiwer_cer = float(jiwer.cer(ground_truth, prediction))

        print("=" * 72)
        print(f"[{i}] image: {rel}")
        print(f"ground_truth: {ground_truth!r}")
        print(f"trocr_pred:   {prediction!r}")
        print(f"calculate_cer (wrapper): {wrapper_cer}")
        print(f"jiwer.cer (raw):         {raw_jiwer_cer}")
        print(f"exact_match:             {ground_truth == prediction}")
        print(f"trocr confidence:        {result.get('confidence')}")

    print("=" * 72)
    print("Done.")


if __name__ == "__main__":
    main()
