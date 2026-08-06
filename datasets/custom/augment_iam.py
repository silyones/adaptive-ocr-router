"""Augment IAM line images into harder degraded variants for router training.

Clean IAM handwriting is ~99.8% TrOCR-dominated, so the router has almost no
routing signal. These degradations (blur, noise, lighting, skew) keep text
human-readable while stressing OCR engines so winners can change.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
IAM_DIR = ROOT / "datasets" / "IAM"
IAM_GT = IAM_DIR / "ground_truth.csv"
CUSTOM_DIR = ROOT / "datasets" / "custom"
CUSTOM_IMAGES = CUSTOM_DIR / "images"
CUSTOM_GT = CUSTOM_DIR / "ground_truth.csv"
DEFAULT_PREVIEW = ROOT / "results" / "augmentation_preview.png"

VARIANT_NAMES = ("blur", "noise", "lighting", "skew")


def _load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def degrade_blur(image: np.ndarray) -> np.ndarray:
    """Heavy Gaussian blur — out-of-focus scan, text still readable."""
    return cv2.GaussianBlur(image, (11, 11), sigmaX=2.8)


def degrade_noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaussian + light salt-and-pepper noise — low-quality photo."""
    noisy = image.astype(np.float32)
    gauss = rng.normal(0.0, 18.0, size=noisy.shape).astype(np.float32)
    noisy = np.clip(noisy + gauss, 0, 255)

    # ~1.2% salt / ~1.2% pepper — visible grain without wiping glyphs.
    flat = noisy.reshape(-1, noisy.shape[-1] if noisy.ndim == 3 else 1)
    n = flat.shape[0]
    n_salt = max(1, int(0.012 * n))
    n_pepper = max(1, int(0.012 * n))
    salt_idx = rng.choice(n, size=n_salt, replace=False)
    pepper_idx = rng.choice(n, size=n_pepper, replace=False)
    flat[salt_idx] = 255
    flat[pepper_idx] = 0
    return flat.reshape(noisy.shape).astype(np.uint8)


def degrade_lighting(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lower contrast + brightness shift — poor lighting / faded ink."""
    alpha = float(rng.uniform(0.45, 0.65))  # contrast
    beta = float(rng.uniform(-35.0, 25.0))  # brightness
    out = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return out


def degrade_skew(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small random rotation — skewed scan, white border filled."""
    angle = float(rng.uniform(-8.0, 8.0))
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Expand canvas slightly so corners aren't clipped.
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def apply_variant(name: str, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if name == "blur":
        return degrade_blur(image)
    if name == "noise":
        return degrade_noise(image, rng)
    if name == "lighting":
        return degrade_lighting(image, rng)
    if name == "skew":
        return degrade_skew(image, rng)
    raise ValueError(f"Unknown variant: {name}")


def _stem_from_rel(image_rel: str) -> str:
    return Path(image_rel).stem


def write_preview_grid(
    samples: list[tuple[np.ndarray, dict[str, np.ndarray], str]],
    out_path: Path,
    cell_h: int = 72,
) -> Path:
    """Before/after grid: original | blur | noise | lighting | skew."""
    if not samples:
        raise ValueError("No samples for preview grid")

    labels = ["original", *VARIANT_NAMES]
    font = cv2.FONT_HERSHEY_SIMPLEX
    header_h = 28
    gap = 6
    rows_img: list[np.ndarray] = []

    for original, variants, caption in samples:
        cells: list[np.ndarray] = []
        ordered = [original] + [variants[name] for name in VARIANT_NAMES]
        for img in ordered:
            h, w = img.shape[:2]
            scale = cell_h / max(h, 1)
            new_w = max(1, int(w * scale))
            resized = cv2.resize(img, (new_w, cell_h), interpolation=cv2.INTER_AREA)
            if resized.ndim == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            cells.append(resized)

        # Pad cells to a common width within the row for alignment.
        max_w = max(c.shape[1] for c in cells)
        padded = []
        for c in cells:
            if c.shape[1] < max_w:
                pad = np.full((cell_h, max_w - c.shape[1], 3), 255, dtype=np.uint8)
                c = np.hstack([c, pad])
            padded.append(c)

        pieces: list[np.ndarray] = []
        for i, c in enumerate(padded):
            pieces.append(c)
            if i < len(padded) - 1:
                pieces.append(np.full((cell_h, gap, 3), 255, dtype=np.uint8))
        row = np.hstack(pieces)

        # Caption strip under the row.
        cap = np.full((22, row.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(cap, caption[:90], (4, 15), font, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
        rows_img.append(np.vstack([row, cap]))

    # Pad rows to equal width before stacking (source lines vary in length).
    max_row_w = max(r.shape[1] for r in rows_img)
    aligned: list[np.ndarray] = []
    for r in rows_img:
        if r.shape[1] < max_row_w:
            pad = np.full((r.shape[0], max_row_w - r.shape[1], 3), 255, dtype=np.uint8)
            r = np.hstack([r, pad])
        aligned.append(r)

    body = np.vstack(aligned)
    col_w = body.shape[1] // len(labels)
    header = np.full((header_h, body.shape[1], 3), 230, dtype=np.uint8)
    for i, lab in enumerate(labels):
        x = i * col_w + 8
        cv2.putText(header, lab, (x, 20), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    grid = np.vstack([header, body])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), grid):
        raise RuntimeError(f"Failed to write preview grid: {out_path}")
    return out_path


def augment_iam(
    *,
    source_limit: int = 500,
    seed: int = 42,
    force: bool = False,
    preview_grid: Path | None = DEFAULT_PREVIEW,
    preview_rows: int = 3,
) -> Path:
    if not IAM_GT.exists():
        raise FileNotFoundError(
            f"Missing {IAM_GT}. Run: uv run python datasets/IAM/load_iam.py"
        )

    gt = pd.read_csv(IAM_GT).head(source_limit)
    if force and CUSTOM_IMAGES.exists():
        shutil.rmtree(CUSTOM_IMAGES)
    CUSTOM_IMAGES.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, str]] = []
    preview_samples: list[tuple[np.ndarray, dict[str, np.ndarray], str]] = []

    for _, row in tqdm(gt.iterrows(), total=len(gt), desc="Augmenting IAM"):
        image_rel = str(row["image_path"])
        text = str(row["text"])
        src_path = IAM_DIR / image_rel
        if not src_path.exists():
            print(f"[warn] missing source image: {src_path}")
            continue

        original = _load_bgr(src_path)
        stem = _stem_from_rel(image_rel)
        variants: dict[str, np.ndarray] = {}

        for name in VARIANT_NAMES:
            degraded = apply_variant(name, original, rng)
            out_name = f"{stem}_{name}.png"
            out_path = CUSTOM_IMAGES / out_name
            if not cv2.imwrite(str(out_path), degraded):
                raise RuntimeError(f"Failed to write {out_path}")
            variants[name] = degraded
            rows.append({"image_path": f"images/{out_name}", "text": text})

        if len(preview_samples) < preview_rows:
            preview_samples.append((original, variants, f"{stem}: {text}"))

    CUSTOM_GT.parent.mkdir(parents=True, exist_ok=True)
    with CUSTOM_GT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Wrote {len(rows)} degraded images under {CUSTOM_IMAGES} "
        f"from {len(gt)} sources -> {CUSTOM_GT}"
    )

    if preview_grid is not None and preview_samples:
        path = write_preview_grid(preview_samples, preview_grid)
        print(f"Preview grid: {path}")

    return CUSTOM_GT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create degraded IAM variants for harder router training."
    )
    parser.add_argument(
        "--source-limit",
        type=int,
        default=500,
        help="How many original IAM rows to augment (default: 500).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing datasets/custom/images before writing.",
    )
    parser.add_argument(
        "--preview-grid",
        type=Path,
        default=DEFAULT_PREVIEW,
        help=f"Before/after PNG path (default: {DEFAULT_PREVIEW}). Use empty to skip.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=3,
        help="How many source images to show in the preview grid (default: 3).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip writing the comparison grid PNG.",
    )
    args = parser.parse_args()

    preview = None if args.no_preview else args.preview_grid
    augment_iam(
        source_limit=args.source_limit,
        seed=args.seed,
        force=args.force,
        preview_grid=preview,
        preview_rows=args.preview_rows,
    )


if __name__ == "__main__":
    main()
