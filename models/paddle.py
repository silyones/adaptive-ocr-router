"""PaddleOCR wrapper.

VRAM note (RTX 4050 6GB): do not load PaddleOCR, EasyOCR, and TrOCR at the
same time. Initialize one engine, run inference, then release/unload before
starting another. These three GPU-backed engines must not run concurrently.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_MODELS_DIR = Path(__file__).resolve().parent

# Lazy singleton — weights load only on first run_paddle() call, not at import.
_ocr: Any | None = None


def _unshadow_local_wrappers() -> None:
    """Avoid `python models/paddle.py` making this file shadow the real paddle pkg."""
    models_resolved = _MODELS_DIR.resolve()
    sys.path[:] = [
        p for p in sys.path if Path(p).resolve() != models_resolved
    ]
    for name in ("paddle", "paddleocr", "easyocr"):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file and Path(mod_file).resolve().parent == models_resolved:
            del sys.modules[name]


def _get_ocr() -> Any:
    global _ocr
    if _ocr is None:
        _unshadow_local_wrappers()
        # Import torch first on Windows so CUDA DLLs load before PaddleOCR.
        import torch  # noqa: F401
        from paddleocr import PaddleOCR

        # paddlepaddle 2.6.x + paddleocr 2.x is the stable Windows CPU combo.
        _ocr = PaddleOCR(lang="en", show_log=False)
    return _ocr


def run_paddle(image_path: str) -> dict:
    """Run PaddleOCR on an image and return text plus mean line confidence."""
    ocr = _get_ocr()
    # PaddleOCR 2.x: list of pages → list of [box, (text, confidence)]
    pages = ocr.ocr(image_path) or []

    texts: list[str] = []
    confidences: list[float] = []
    for page in pages:
        if not page:
            continue
        for line in page:
            if not line or len(line) < 2:
                continue
            entry = line[1]
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                texts.append(str(entry[0]))
                confidences.append(float(entry[1]))

    text = " ".join(texts).strip()
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    # Paddle returns confidence in [0, 1]; scale to [0, 100] to match Tesseract.
    if confidences and confidence <= 1.0:
        confidence *= 100.0

    return {"text": text, "confidence": confidence}


if __name__ == "__main__":
    images_dir = Path(__file__).resolve().parents[1] / "datasets" / "IAM" / "images"
    sample = next(images_dir.glob("*.png"), None)
    if sample is None:
        raise SystemExit(f"No PNG images found in {images_dir}")

    result = run_paddle(str(sample))
    print(f"image: {sample.name}")
    print(result)
