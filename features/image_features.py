"""OpenCV-only image features for OCR routing (no ML models)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _load_gray(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return image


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
            # Horizontal-ish lines: theta near 0 or pi; vertical near pi/2.
            # Convert to deviation from horizontal in degrees, clipped to [-45, 45].
            angle = (theta * 180.0 / np.pi) - 90.0
            if angle < -45.0:
                angle += 90.0
            elif angle > 45.0:
                angle -= 90.0
            angles.append(float(angle))

    if angles:
        return float(np.median(angles))

    # Fallback: orientation of the largest text-like contour.
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 10:
        return 0.0
    (_, _), (w, h), angle = cv2.minAreaRect(largest)
    # OpenCV minAreaRect angle is in [-90, 0); normalize toward text baseline.
    if w < h:
        angle = angle + 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0
    return float(angle)


def _stroke_density(gray: np.ndarray) -> float:
    """Ratio of ink pixels to total after Otsu binarization."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = int(np.count_nonzero(binary))
    total = int(binary.size)
    return float(ink / total) if total else 0.0


def _illumination(gray: np.ndarray) -> float:
    """Mean brightness in [0, 255]."""
    return float(gray.mean())


def extract_features(image_path: str) -> dict:
    """Extract the six routing features from an image path."""
    gray = _load_gray(image_path)
    return {
        "blur": _blur(gray),
        "contrast": _contrast(gray),
        "noise": _noise(gray),
        "skew": _skew(gray),
        "stroke_density": _stroke_density(gray),
        "illumination": _illumination(gray),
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
