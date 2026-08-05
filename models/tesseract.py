"""Tesseract OCR wrapper."""

from __future__ import annotations

from pathlib import Path

import pytesseract
from PIL import Image

# Windows installer is often present but not yet on PATH.
_TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if _TESSERACT_EXE.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_TESSERACT_EXE)


def run_tesseract(image_path: str) -> dict:
    """Run Tesseract on an image and return text plus mean word confidence."""
    image = Image.open(image_path)
    text = pytesseract.image_to_string(image).strip()

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    confidences = [float(c) for c in data["conf"] if int(float(c)) != -1]
    confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return {"text": text, "confidence": confidence}


if __name__ == "__main__":
    images_dir = Path(__file__).resolve().parents[1] / "datasets" / "IAM" / "images"
    sample = next(images_dir.glob("*.png"), None)
    if sample is None:
        raise SystemExit(f"No PNG images found in {images_dir}")

    result = run_tesseract(str(sample))
    print(f"image: {sample.name}")
    print(result)
