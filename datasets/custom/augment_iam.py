"""Augment IAM line images into multi-severity degraded variants.

Clean IAM is ~99.8% TrOCR-dominated. Each degradation type is emitted at
moderate / severe so engines actually fail and the router gets real signal.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
IAM_DIR = ROOT / "datasets" / "IAM"
IAM_GT = IAM_DIR / "ground_truth.csv"
CUSTOM_DIR = ROOT / "datasets" / "custom"
CUSTOM_IMAGES = CUSTOM_DIR / "images"
CUSTOM_GT = CUSTOM_DIR / "ground_truth.csv"
DEFAULT_PREVIEW = ROOT / "results" / "augmentation_preview.png"

DEGRADATION_TYPES = ("blur", "noise", "lighting", "skew", "downscale", "jpeg")
SEVERITIES = ("moderate", "severe")

BLUR_PARAMS = {
    "moderate": {"ksize": 21, "sigmaX": 5.0},
    "severe": {"ksize": 35, "sigmaX": 9.0},
}
NOISE_PARAMS = {
    "moderate": {"gauss_std": 40.0, "salt_frac": 0.03, "pepper_frac": 0.03},
    "severe": {"gauss_std": 70.0, "salt_frac": 0.06, "pepper_frac": 0.06},
}
LIGHTING_PARAMS = {
    "moderate": {"alpha": (0.30, 0.45), "beta": (-50.0, 40.0)},
    "severe": {"alpha": (0.15, 0.25), "beta": (-70.0, 55.0)},
}
# Harder skew: edge characters stay on-canvas via PIL expand=True.
SKEW_PARAMS = {
    "moderate": 20.0,
    "severe": 38.0,  # within +/-35-40 deg
}
DOWNSCALE_PARAMS = {
    "moderate": 0.30,
    "severe": 0.12,  # within 10-15%
}
JPEG_PARAMS = {
    "moderate": {"quality": 40},
    "severe": {"quality": 15},
}

VARIANT_NAMES = DEGRADATION_TYPES
GT_FIELDS = ("image_path", "text", "degradation_type", "degradation_severity")


def _load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def _bgr_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _odd_ksize(k: int) -> int:
    k = int(k)
    return k if k % 2 == 1 else k + 1


def degrade_blur(image: np.ndarray, severity: str) -> tuple[np.ndarray, dict[str, Any]]:
    p = BLUR_PARAMS[severity]
    k = _odd_ksize(p["ksize"])
    sigma = float(p["sigmaX"])
    out = cv2.GaussianBlur(image, (k, k), sigmaX=sigma)
    return out, {"ksize": (k, k), "sigmaX": sigma}


def degrade_noise(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    p = NOISE_PARAMS[severity]
    gauss_std = float(p["gauss_std"])
    salt_frac = float(p["salt_frac"])
    pepper_frac = float(p["pepper_frac"])

    noisy = image.astype(np.float32)
    gauss = rng.normal(0.0, gauss_std, size=noisy.shape).astype(np.float32)
    noisy = np.clip(noisy + gauss, 0, 255)

    flat = noisy.reshape(-1, noisy.shape[-1] if noisy.ndim == 3 else 1)
    n = flat.shape[0]
    n_salt = max(1, int(salt_frac * n))
    n_pepper = max(1, int(pepper_frac * n))
    salt_idx = rng.choice(n, size=n_salt, replace=False)
    pepper_idx = rng.choice(n, size=n_pepper, replace=False)
    flat[salt_idx] = 255
    flat[pepper_idx] = 0
    out = flat.reshape(noisy.shape).astype(np.uint8)
    return out, {
        "gauss_std": gauss_std,
        "salt_frac": salt_frac,
        "pepper_frac": pepper_frac,
        "n_salt": n_salt,
        "n_pepper": n_pepper,
        "pixels": n,
    }


def degrade_lighting(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    p = LIGHTING_PARAMS[severity]
    a0, a1 = p["alpha"]
    b0, b1 = p["beta"]
    alpha = float(rng.uniform(a0, a1))
    beta = float(rng.uniform(b0, b1))
    out = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return out, {
        "alpha_contrast": alpha,
        "beta_brightness": beta,
        "alpha_range": (a0, a1),
        "beta_range": (b0, b1),
    }


def degrade_skew(
    image: np.ndarray, severity: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rotate with PIL expand=True so text is not cropped off the canvas."""
    max_angle = float(SKEW_PARAMS[severity])
    angle = float(rng.uniform(-max_angle, max_angle))
    pil = _bgr_to_pil(image)
    # PIL rotate is counter-clockwise; expand keeps full content on white.
    rotated = pil.rotate(angle, expand=True, fillcolor=(255, 255, 255), resample=Image.Resampling.BILINEAR)
    out = _pil_to_bgr(rotated)
    return out, {
        "angle_deg": angle,
        "max_abs_angle": max_angle,
        "expand": True,
        "out_size": (out.shape[1], out.shape[0]),
    }


def degrade_downscale(image: np.ndarray, severity: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Downscale then upscale — simulate a low-res phone photo."""
    scale = float(DOWNSCALE_PARAMS[severity])
    h, w = image.shape[:2]
    small_w = max(1, int(round(w * scale)))
    small_h = max(1, int(round(h * scale)))
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return out, {"scale": scale, "small_size": (small_w, small_h), "restored_size": (w, h)}


def degrade_jpeg(image: np.ndarray, severity: str) -> tuple[np.ndarray, dict[str, Any]]:
    """JPEG save/reload artifacts — realistic phone/email compression."""
    quality = int(JPEG_PARAMS[severity]["quality"])
    pil = _bgr_to_pil(image)
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    size_bytes = buf.tell()
    buf.seek(0)
    reloaded = Image.open(buf)
    out = _pil_to_bgr(reloaded)
    return out, {"quality": quality, "jpeg_bytes": size_bytes}


def apply_variant(
    name: str, severity: str, image: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, Any]]:
    if severity not in SEVERITIES:
        raise ValueError(f"Unknown severity: {severity}")
    if name == "blur":
        return degrade_blur(image, severity)
    if name == "noise":
        return degrade_noise(image, severity, rng)
    if name == "lighting":
        return degrade_lighting(image, severity, rng)
    if name == "skew":
        return degrade_skew(image, severity, rng)
    if name == "downscale":
        return degrade_downscale(image, severity)
    if name == "jpeg":
        return degrade_jpeg(image, severity)
    raise ValueError(f"Unknown degradation type: {name}")


def variant_key(dtype: str, severity: str) -> str:
    return f"{dtype}_{severity}"


def _stem_from_rel(image_rel: str) -> str:
    return Path(image_rel).stem


def write_preview_grid(
    samples: list[tuple[np.ndarray, dict[str, np.ndarray], str]],
    out_path: Path,
    labels: list[str] | None = None,
    cell_h: int = 72,
) -> Path:
    """Before/after grid. ``variants`` keys must match ``labels[1:]``."""
    if not samples:
        raise ValueError("No samples for preview grid")

    if labels is None:
        labels = ["original", *[variant_key(t, "severe") for t in DEGRADATION_TYPES]]

    font = cv2.FONT_HERSHEY_SIMPLEX
    header_h = 28
    gap = 6
    rows_img: list[np.ndarray] = []

    for original, variants, caption in samples:
        cells: list[np.ndarray] = []
        ordered = [original] + [variants[lab] for lab in labels[1:]]
        for img in ordered:
            h, w = img.shape[:2]
            scale = cell_h / max(h, 1)
            new_w = max(1, int(w * scale))
            resized = cv2.resize(img, (new_w, cell_h), interpolation=cv2.INTER_AREA)
            if resized.ndim == 2:
                resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
            cells.append(resized)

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

        cap = np.full((22, row.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(cap, caption[:90], (4, 15), font, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
        rows_img.append(np.vstack([row, cap]))

    max_row_w = max(r.shape[1] for r in rows_img)
    aligned: list[np.ndarray] = []
    for r in rows_img:
        if r.shape[1] < max_row_w:
            pad = np.full((r.shape[0], max_row_w - r.shape[1], 3), 255, dtype=np.uint8)
            r = np.hstack([r, pad])
        aligned.append(r)

    body = np.vstack(aligned)
    col_w = max(1, body.shape[1] // len(labels))
    header = np.full((header_h, body.shape[1], 3), 230, dtype=np.uint8)
    for i, lab in enumerate(labels):
        x = i * col_w + 4
        cv2.putText(header, lab, (x, 20), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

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
    n_types = len(DEGRADATION_TYPES)
    n_sev = len(SEVERITIES)

    for _, row in tqdm(gt.iterrows(), total=len(gt), desc="Augmenting IAM"):
        image_rel = str(row["image_path"])
        text = str(row["text"])
        src_path = IAM_DIR / image_rel
        if not src_path.exists():
            print(f"[warn] missing source image: {src_path}")
            continue

        original = _load_bgr(src_path)
        stem = _stem_from_rel(image_rel)
        preview_variants: dict[str, np.ndarray] = {}

        for dtype in DEGRADATION_TYPES:
            for severity in SEVERITIES:
                degraded, _params = apply_variant(dtype, severity, original, rng)
                key = variant_key(dtype, severity)
                out_name = f"{stem}_{key}.png"
                out_path = CUSTOM_IMAGES / out_name
                if not cv2.imwrite(str(out_path), degraded):
                    raise RuntimeError(f"Failed to write {out_path}")
                rows.append(
                    {
                        "image_path": f"images/{out_name}",
                        "text": text,
                        "degradation_type": dtype,
                        "degradation_severity": severity,
                    }
                )
                if severity == "severe":
                    preview_variants[key] = degraded

        if len(preview_samples) < preview_rows:
            preview_samples.append((original, preview_variants, f"{stem}: {text}"))

    CUSTOM_GT.parent.mkdir(parents=True, exist_ok=True)
    with CUSTOM_GT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(GT_FIELDS))
        writer.writeheader()
        writer.writerows(rows)

    per_source = n_types * n_sev
    print(
        f"Wrote {len(rows)} degraded images under {CUSTOM_IMAGES} "
        f"from {len(gt)} sources ({per_source} variants each: "
        f"{n_types} types x {n_sev} severities) -> {CUSTOM_GT}"
    )

    if preview_grid is not None and preview_samples:
        path = write_preview_grid(preview_samples, preview_grid)
        print(f"Preview grid (original + *_severe): {path}")

    return CUSTOM_GT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create multi-severity degraded IAM variants for harder router training."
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
        help=f"Before/after PNG path (default: {DEFAULT_PREVIEW}).",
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
