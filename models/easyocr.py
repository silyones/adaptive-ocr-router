"""EasyOCR wrapper.

VRAM note (RTX 4050 6GB): do not load EasyOCR, PaddleOCR, and TrOCR at the
same time. Initialize one engine, run inference, then release/unload before
starting another. These three GPU-backed engines must not run concurrently.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_MODELS_DIR = Path(__file__).resolve().parent

# Lazy singleton — weights load only on first run_easyocr() call, not at import.
_reader: Any | None = None


def _unshadow_local_wrappers() -> None:
    """Avoid `python models/easyocr.py` making this file shadow the real easyocr pkg."""
    models_resolved = _MODELS_DIR.resolve()
    sys.path[:] = [
        p for p in sys.path if Path(p).resolve() != models_resolved
    ]
    for name in ("easyocr", "paddle", "paddleocr"):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve().parent == models_resolved:
            del sys.modules[name]


def _get_reader() -> Any:
    global _reader
    if _reader is None:
        _unshadow_local_wrappers()
        # Import torch first on Windows so CUDA DLLs load before EasyOCR.
        import torch  # noqa: F401
        import easyocr

        _reader = easyocr.Reader(["en"], verbose=False)
    return _reader


def run_easyocr(image_path: str) -> dict:
    """Run EasyOCR on an image and return text plus mean detection confidence."""
    reader = _get_reader()
    # Each hit: (bbox, text, confidence) with confidence in [0, 1].
    results = reader.readtext(image_path)

    texts: list[str] = []
    confidences: list[float] = []
    for item in results:
        if len(item) < 3:
            continue
        texts.append(str(item[1]))
        confidences.append(float(item[2]))

    text = " ".join(texts).strip()
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    # EasyOCR returns confidence in [0, 1]; scale to [0, 100] to match Tesseract.
    if confidences and confidence <= 1.0:
        confidence *= 100.0

    return {"text": text, "confidence": confidence}


if __name__ == "__main__":
    images_dir = Path(__file__).resolve().parents[1] / "datasets" / "IAM" / "images"
    sample = next(images_dir.glob("*.png"), None)
    if sample is None:
        raise SystemExit(f"No PNG images found in {images_dir}")

    result = run_easyocr(str(sample))
    print(f"image: {sample.name}")
    print(result)
