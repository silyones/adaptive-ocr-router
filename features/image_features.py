"""OpenCV-only image features for OCR routing (no ML models)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Core six (original) + four layout/shape features.
FEATURE_KEYS_OLD = (
    "blur",
    "contrast",
    "noise",
    "skew",
    "stroke_density",
    "illumination",
)
FEATURE_KEYS_NEW = (
    "text_density",
    "avg_char_height",
    "line_spacing_estimate",
    "aspect_ratio",
)
FEATURE_KEYS = (*FEATURE_KEYS_OLD, *FEATURE_KEYS_NEW)


def _load_gray(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


def _binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Otsu binary with ink as foreground (255)."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def _blur(gray: np.ndarray) -> float:
    """Variance of Laplacian — lower means blurrier."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _contrast(gray: np.ndarray) -> float:
    """Std deviation of pixel intensities."""
    return float(gray.std())


def _noise(gray: np.ndarray) -> float:
    """Local variance estimate via blur residual energy."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray.astype(np.float64) - blurred.astype(np.float64)
    return float(residual.var())


def _skew(gray: np.ndarray) -> float:
    """Estimate skew angle in degrees via Hough lines (fallback: minAreaRect)."""
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        10,
    )
    edges = cv2.Canny(binary, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, threshold=80)

    angles: list[float] = []
    if lines is not None:
        for line in lines[:50]:
            rho, theta = line[0]
            angle = (theta * 180.0 / np.pi) - 90.0
            if angle < -45.0:
                angle += 90.0
            elif angle > 45.0:
                angle -= 90.0
            angles.append(float(angle))

    if angles:
        return float(np.median(angles))

    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 10:
        return 0.0
    (_, _), (w, h), angle = cv2.minAreaRect(largest)
    if w < h:
        angle = angle + 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0
    return float(angle)


def _stroke_density(gray: np.ndarray) -> float:
    """Ratio of ink pixels to total after Otsu binarization."""
    binary = _binarize_ink(gray)
    ink = int(np.count_nonzero(binary))
    total = int(binary.size)
    return float(ink / total) if total else 0.0


def _illumination(gray: np.ndarray) -> float:
    """Mean brightness in [0, 255]."""
    return float(gray.mean())


def _char_components(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (stats, areas) for character-like connected components.

    Filters out the background label and tiny/huge noise blobs.
    stats columns: cv2.CC_STAT_LEFT/TOP/WIDTH/HEIGHT/AREA
    """
    h, w = binary.shape[:2]
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if n_labels <= 1:
        return np.zeros((0, 5), dtype=np.int32), np.zeros(0, dtype=np.int32)

    # Skip background (label 0).
    stats = stats[1:]
    areas = stats[:, cv2.CC_STAT_AREA]
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    widths = stats[:, cv2.CC_STAT_WIDTH]

    min_area = max(4, int(0.00005 * h * w))
    max_area = int(0.25 * h * w)
    min_h = max(2, int(0.02 * h))
    max_h = int(0.95 * h)
    keep = (
        (areas >= min_area)
        & (areas <= max_area)
        & (heights >= min_h)
        & (heights <= max_h)
        & (widths >= 1)
        & (widths <= int(0.8 * w))
    )
    return stats[keep], areas[keep]


def _text_density(gray: np.ndarray) -> float:
    """Ratio of character-like connected-component area to image area."""
    binary = _binarize_ink(gray)
    _stats, areas = _char_components(binary)
    total = int(binary.size)
    if total == 0 or len(areas) == 0:
        return 0.0
    return float(areas.sum() / total)


def _avg_char_height(gray: np.ndarray) -> float:
    """Mean bounding-box height of character-like connected components."""
    binary = _binarize_ink(gray)
    stats, _areas = _char_components(binary)
    if len(stats) == 0:
        return 0.0
    return float(stats[:, cv2.CC_STAT_HEIGHT].mean())


def _line_spacing_estimate(gray: np.ndarray) -> float:
    """Mean gap between horizontal ink-density peaks (row-wise projection)."""
    binary = _binarize_ink(gray)
    # Row-wise ink density.
    projection = binary.sum(axis=1).astype(np.float64)
    if projection.size < 3 or projection.max() <= 0:
        return 0.0

    # Smooth slightly to reduce spurious peaks.
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smooth = np.convolve(projection, kernel, mode="same")
    thresh = 0.3 * float(smooth.max())

    # Peak = local maximum above threshold.
    peaks: list[int] = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= thresh and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            if not peaks or (i - peaks[-1]) >= 3:
                peaks.append(i)
            elif smooth[i] > smooth[peaks[-1]]:
                peaks[-1] = i

    if len(peaks) < 2:
        return 0.0
    gaps = np.diff(np.asarray(peaks, dtype=np.float64))
    return float(gaps.mean())


def _aspect_ratio(gray: np.ndarray) -> float:
    """Image width / height."""
    h, w = gray.shape[:2]
    if h <= 0:
        return 0.0
    return float(w) / float(h)


def extract_features(image_path: str) -> dict[str, float]:
    """Extract the full routing feature vector from an image path."""
    gray = _load_gray(image_path)
    return {
        "blur": _blur(gray),
        "contrast": _contrast(gray),
        "noise": _noise(gray),
        "skew": _skew(gray),
        "stroke_density": _stroke_density(gray),
        "illumination": _illumination(gray),
        "text_density": _text_density(gray),
        "avg_char_height": _avg_char_height(gray),
        "line_spacing_estimate": _line_spacing_estimate(gray),
        "aspect_ratio": _aspect_ratio(gray),
    }


if __name__ == "__main__":
    images_dir = Path(__file__).resolve().parents[1] / "datasets" / "IAM" / "images"
    sample = next(images_dir.glob("*.png"), None)
    if sample is None:
        raise SystemExit(f"No PNG images found in {images_dir}")

    features = extract_features(str(sample))
    print(f"image: {sample.name}")
    for key, value in features.items():
        print(f"  {key}: {value:.6f}")
