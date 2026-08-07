"""Inference-time OCR router: features → predicted CER → engine(s) → optional fuse."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features.image_features import extract_features  # noqa: E402
from fusion.confidence import align_outputs, fuse_by_confidence  # noqa: E402
from models.paddle import run_paddle  # noqa: E402
from models.tesseract import run_tesseract  # noqa: E402
from models.trocr import run_trocr  # noqa: E402

DEFAULT_MODEL = ROOT / "router" / "router_model_custom_weighted.joblib"
ENGINE_NAMES = ["tesseract", "paddle", "trocr"]
ENGINE_RUNNERS = {
    "tesseract": run_tesseract,
    "paddle": run_paddle,
    "trocr": run_trocr,
}
FEATURE_COLS = [
    "blur",
    "contrast",
    "noise",
    "skew",
    "stroke_density",
    "illumination",
]

DEMO_IMAGES = [
    ROOT / "datasets" / "IAM" / "images" / "test_0000.png",
    ROOT / "datasets" / "IAM" / "images" / "test_0001.png",
    ROOT / "datasets" / "custom" / "images" / "train_0000_blur_severe.png",
    ROOT / "datasets" / "custom" / "images" / "train_0000_lighting_severe.png",
    ROOT / "datasets" / "custom" / "images" / "train_0000_noise_severe.png",
]


def load_router(model_path: Path | str = DEFAULT_MODEL) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Router model not found: {path}")
    payload = joblib.load(path)
    if "model" not in payload:
        raise ValueError(f"Unexpected joblib payload (missing 'model'): {path}")
    return payload


def predict_cers(
    image_path: str | Path,
    payload: dict[str, Any],
) -> dict[str, float]:
    """Return predicted CER per engine for one image."""
    feature_cols = list(payload.get("feature_cols") or FEATURE_COLS)
    engine_names = list(payload.get("engine_names") or ENGINE_NAMES)
    feats = extract_features(str(image_path))
    x = np.array([[float(feats[c]) for c in feature_cols]], dtype=float)
    pred = np.asarray(payload["model"].predict(x)[0], dtype=float)
    return {name: float(pred[i]) for i, name in enumerate(engine_names)}


def select_engines(
    predicted_cer: dict[str, float],
    closeness_threshold: float = 0.05,
) -> list[str]:
    """Pick top-1, or top-2 when the runner-up CER is within ``closeness_threshold``."""
    if not predicted_cer:
        raise ValueError("predicted_cer is empty")
    ordered = sorted(predicted_cer.items(), key=lambda kv: kv[1])
    best_name, best_cer = ordered[0]
    if len(ordered) == 1:
        return [best_name]
    second_name, second_cer = ordered[1]
    if (second_cer - best_cer) <= closeness_threshold:
        return [best_name, second_name]
    return [best_name]


def run_engines(image_path: str | Path, engines: list[str]) -> list[dict[str, Any]]:
    """Run selected OCR wrappers sequentially (VRAM-safe)."""
    results: list[dict[str, Any]] = []
    for name in engines:
        runner = ENGINE_RUNNERS.get(name)
        if runner is None:
            raise ValueError(f"Unknown engine: {name}")
        out = runner(str(image_path))
        results.append(
            {
                "engine": name,
                "text": str(out.get("text") or ""),
                "confidence": out.get("confidence"),
            }
        )
    return results


def fuse_outputs(engine_outputs: list[dict[str, Any]]) -> str:
    if not engine_outputs:
        return ""
    if len(engine_outputs) == 1:
        return engine_outputs[0]["text"]
    if len(engine_outputs) == 2:
        a, b = engine_outputs
        pairs = align_outputs(
            a["text"],
            a.get("confidence"),
            b["text"],
            b.get("confidence"),
        )
        return fuse_by_confidence(pairs)
    from fusion.voting import majority_vote

    return majority_vote(engine_outputs)


def route_image(
    image_path: str | Path,
    model_path: Path | str = DEFAULT_MODEL,
    closeness_threshold: float = 0.05,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full inference: features → CER predict → top-1/2 engines → optional fuse."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    bundle = payload if payload is not None else load_router(model_path)
    predicted_cer = predict_cers(path, bundle)
    chosen = select_engines(predicted_cer, closeness_threshold=closeness_threshold)
    engine_outputs = run_engines(path, chosen)
    text = fuse_outputs(engine_outputs)

    return {
        "image_path": str(path),
        "predicted_cer": predicted_cer,
        "chosen_engines": chosen,
        "engine_outputs": engine_outputs,
        "fused": len(chosen) > 1,
        "text": text,
    }


def _print_result(result: dict[str, Any]) -> None:
    name = Path(result["image_path"]).name
    chosen = result["chosen_engines"]
    cer = result["predicted_cer"]
    cer_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(cer.items(), key=lambda kv: kv[1]))
    mode = "fuse" if result["fused"] else "single"
    print(f"\n=== {name} ===")
    print(f"  predicted CER: {cer_str}")
    print(f"  chosen ({mode}): {', '.join(chosen)}")
    for eo in result["engine_outputs"]:
        conf = eo.get("confidence")
        conf_s = f"{conf:.1f}" if isinstance(conf, (int, float)) else str(conf)
        preview = (eo["text"][:80] + "…") if len(eo["text"]) > 80 else eo["text"]
        print(f"  [{eo['engine']}] conf={conf_s}  text={preview!r}")
    print(f"  final: {result['text']!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Route an image to the best OCR engine(s) and optionally fuse."
    )
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=None,
        help="Image path (repeatable). Default: 5 clean/degraded demo images.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=f"Router joblib (default: {DEFAULT_MODEL.name}).",
    )
    parser.add_argument(
        "--closeness-threshold",
        type=float,
        default=0.05,
        help="Run top-2 when |CER_2 - CER_1| <= this (default: 0.05).",
    )
    args = parser.parse_args()

    images = args.image if args.image else DEMO_IMAGES
    payload = load_router(args.model)
    print(f"Loaded router: {args.model}")
    print(f"closeness_threshold={args.closeness_threshold}")

    for img in images:
        if not Path(img).is_file():
            print(f"\n=== {img} ===\n  SKIP (missing)")
            continue
        result = route_image(
            img,
            model_path=args.model,
            closeness_threshold=args.closeness_threshold,
            payload=payload,
        )
        _print_result(result)


if __name__ == "__main__":
    main()
