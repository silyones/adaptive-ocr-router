"""Download Teklia/IAM-line from Hugging Face and cache as PNGs + CSV."""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

# Local top-level datasets/ can shadow the Hugging Face package on sys.path.
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path = [
    p
    for p in sys.path
    if p not in ("", ".") and Path(p).resolve() != _REPO_ROOT.resolve()
]

from datasets import load_dataset  # noqa: E402
from PIL import Image  # noqa: E402

DATASET_ID = "Teklia/IAM-line"
SPLITS = ("train", "validation", "test")

ROOT = Path(__file__).resolve().parent
IMAGES_DIR = ROOT / "images"
GROUND_TRUTH_CSV = ROOT / "ground_truth.csv"


def load_iam(*, force: bool = False) -> Path:
    if GROUND_TRUTH_CSV.exists() and not force:
        print(f"Skipping download — found {GROUND_TRUTH_CSV}")
        return GROUND_TRUTH_CSV

    if force:
        if IMAGES_DIR.exists():
            shutil.rmtree(IMAGES_DIR)
        if GROUND_TRUTH_CSV.exists():
            GROUND_TRUTH_CSV.unlink()

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(DATASET_ID)
    rows: list[dict[str, str]] = []

    for split in SPLITS:
        split_data = dataset[split]
        width = max(len(str(len(split_data) - 1)), 1)

        for idx in range(len(split_data)):
            sample = split_data[idx]
            image: Image.Image = sample["image"]
            text = sample["text"]

            filename = f"{split}_{idx:0{width}d}.png"
            image_path = IMAGES_DIR / filename
            image.save(image_path, format="PNG")

            rows.append(
                {
                    "image_path": str(image_path.relative_to(ROOT).as_posix()),
                    "text": text,
                }
            )

        print(f"Saved {len(split_data)} images from split={split!r}")

    with GROUND_TRUTH_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {GROUND_TRUTH_CSV}")
    return GROUND_TRUTH_CSV


def main() -> None:
    load_iam()


if __name__ == "__main__":
    main()
