"""TrOCR wrapper (microsoft/trocr-base-handwritten).

VRAM note (RTX 4050 6GB): TrOCR is the heaviest engine here. Do not load it
alongside PaddleOCR or EasyOCR. Run one GPU engine at a time, then call
torch.cuda.empty_cache() (done after each inference below).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_ID = "microsoft/trocr-base-handwritten"

# Lazy singletons — weights load only on first run_trocr() call, not at import.
_processor: Any | None = None
_model: Any | None = None
_device: str | None = None


def _get_device() -> str:
    global _device
    if _device is None:
        import torch

        _device = "cuda" if torch.cuda.is_available() else "cpu"
    return _device


def _get_model() -> tuple[Any, Any]:
    global _processor, _model
    if _processor is None or _model is None:
        import torch
        from transformers import (
            RobertaTokenizer,
            TrOCRProcessor,
            ViTImageProcessor,
            VisionEncoderDecoderModel,
        )

        device = _get_device()
        # transformers 5.x breaks TrOCRProcessor.from_pretrained() tokenizer
        # init; build from image processor + RobertaTokenizer explicitly.
        image_processor = ViTImageProcessor.from_pretrained(MODEL_ID)
        tokenizer = RobertaTokenizer.from_pretrained(MODEL_ID)
        _processor = TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)
        _model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
        _model.to(device)
        _model.eval()
    return _processor, _model


def _mean_token_confidence(outputs: Any) -> float | None:
    """Mean softmax probability of the generated token ids, or None."""
    import torch

    scores = getattr(outputs, "scores", None)
    sequences = getattr(outputs, "sequences", None)
    if not scores or sequences is None:
        return None

    # scores[t] aligns with sequences[:, t + 1] (after decoder start token).
    token_probs: list[float] = []
    seq = sequences[0]
    for t, step_logits in enumerate(scores):
        token_index = t + 1
        if token_index >= seq.shape[0]:
            break
        token_id = int(seq[token_index].item())
        probs = torch.softmax(step_logits[0].float(), dim=-1)
        token_probs.append(float(probs[token_id].item()))

    if not token_probs:
        return None
    # Scale to 0–100 to match other engine wrappers.
    return (sum(token_probs) / len(token_probs)) * 100.0


def run_trocr(image_path: str) -> dict:
    """Run TrOCR on an image; return text and mean token confidence."""
    import torch
    from PIL import Image

    processor, model = _get_model()
    device = _get_device()

    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    try:
        with torch.inference_mode():
            outputs = model.generate(
                pixel_values,
                max_new_tokens=128,
                output_scores=True,
                return_dict_in_generate=True,
            )
        text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
        text = text.strip()
        confidence = _mean_token_confidence(outputs)
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()

    return {"text": text, "confidence": confidence}


if __name__ == "__main__":
    images_dir = Path(__file__).resolve().parents[1] / "datasets" / "IAM" / "images"
    sample = next(images_dir.glob("*.png"), None)
    if sample is None:
        raise SystemExit(f"No PNG images found in {images_dir}")

    result = run_trocr(str(sample))
    print(f"image: {sample.name}")
    print(f"device: {_get_device()}")
    print(result)
