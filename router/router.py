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

# RF + original 6 features outperformed XGBoost and the 10-feature set on
# minority-case ranking accuracy (34.88% vs 20.9-27.9%); kept as the feature set.
# Two trained variants exist after the hyperparameter sweep:
#   balanced            — n=200, depth=None, leaf=1, weight≈18.8 (overall 93.47%)
#   minority_optimized  — n=100, depth=10, leaf=5, weight=40 (minority 44.19%)
# Default inference uses "balanced" so Section 13 headline numbers stay reproducible.
# See results/ for the 4-way comparison and the tuning grid.
MODEL_VARIANTS = {
    "balanced": ROOT / "router" / "router_model_balanced.joblib",
    "minority_optimized": ROOT / "router" / "router_model_minority_optimized.joblib",
}
DEFAULT_VARIANT = "balanced"
DEFAULT_MODEL = MODEL_VARIANTS[DEFAULT_VARIANT]
DEFAULT_SIMILARITY_THRESHOLD = 0.6
ENGINE_NAMES = ["tesseract", "paddle", "trocr"]
ENGINE_RUNNERS = {
    "tesseract": run_tesseract,
    "paddle": run_paddle,
    "trocr": run_trocr,
}
# Default inference uses the winning old-6 feature set stored in the joblib
# payload (feature_cols). This list is only a fallback if the payload omits them.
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


def resolve_model_path(
    model: Path | str | None = None,
    variant: str = DEFAULT_VARIANT,
) -> Path:
    """Resolve --model (explicit path) or --model-variant to a joblib file."""
    if model is not None:
        return Path(model)
    key = (variant or DEFAULT_VARIANT).strip().lower()
    if key not in MODEL_VARIANTS:
        raise ValueError(
            f"Unknown model variant {variant!r}. Choose from {sorted(MODEL_VARIANTS)}"
        )
    return MODEL_VARIANTS[key]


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


def fuse_outputs(
    engine_outputs: list[dict[str, Any]],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> tuple[str, dict[str, Any]]:
    if not engine_outputs:
        return "", {"mode": "empty"}
    if len(engine_outputs) == 1:
        return engine_outputs[0]["text"], {"mode": "single"}
    if len(engine_outputs) == 2:
        a, b = engine_outputs
        pairs = align_outputs(
            a["text"],
            a.get("confidence"),
            b["text"],
            b.get("confidence"),
        )
        return fuse_by_confidence(
            pairs,
            similarity_threshold=similarity_threshold,
            text_a=a["text"],
            conf_a=a.get("confidence"),
            text_b=b["text"],
            conf_b=b.get("confidence"),
        )
    from fusion.voting import majority_vote

    return majority_vote(engine_outputs, similarity_threshold=similarity_threshold), {
        "mode": "majority_vote"
    }


def route_image(
    image_path: str | Path,
    model_path: Path | str = DEFAULT_MODEL,
    closeness_threshold: float = 0.05,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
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
    text, fuse_info = fuse_outputs(
        engine_outputs,
        similarity_threshold=similarity_threshold,
    )

    return {
        "image_path": str(path),
        "predicted_cer": predicted_cer,
        "chosen_engines": chosen,
        "engine_outputs": engine_outputs,
        "fused": len(chosen) > 1,
        "fuse_info": fuse_info,
        "text": text,
    }


def _print_result(result: dict[str, Any]) -> None:
    name = Path(result["image_path"]).name
    chosen = result["chosen_engines"]
    cer = result["predicted_cer"]
    ordered = sorted(cer.items(), key=lambda kv: kv[1])
    cer_str = ", ".join(f"{k}={v:.4f}" for k, v in ordered)
    mode = "fuse" if result["fused"] else "single"
    print(f"\n=== {name} ===")
    print(f"  predicted CER: {cer_str}")
    if len(ordered) >= 2:
        gap = ordered[1][1] - ordered[0][1]
        print(f"  predicted top-2 gap: {gap:.4f}")
    print(f"  chosen ({mode}): {', '.join(chosen)}")
    for eo in result["engine_outputs"]:
        conf = eo.get("confidence")
        conf_s = f"{conf:.1f}" if isinstance(conf, (int, float)) else str(conf)
        print(f"  [{eo['engine']}] conf={conf_s}")
        print(f"    BEFORE: {eo['text']!r}")
    if result["fused"]:
        info = result.get("fuse_info") or {}
        sim = info.get("similarity")
        fmode = info.get("mode")
        thr = info.get("similarity_threshold")
        if sim is not None and thr is not None:
            print(f"  similarity={sim:.3f}  threshold={thr}  fuse_mode={fmode}")
        else:
            print(f"  fuse_mode={fmode}")
        print(f"  AFTER  : {result['text']!r}")
        texts = [eo["text"] for eo in result["engine_outputs"]]
        fused = result["text"]
        if fmode == "confidence_fallback":
            print("  note: low similarity -> returned full higher-confidence engine text")
        elif fused in texts:
            print("  note: fused text identical to one engine (agreement / one side won all)")
        elif not fused:
            print("  note: fused text empty")
        else:
            print("  note: fused text differs from both engines (token-level mix)")
    else:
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
        "--model-variant",
        choices=sorted(MODEL_VARIANTS),
        default=DEFAULT_VARIANT,
        help=(
            'Which trained router to load: "balanced" (default, best overall CER/time) '
            'or "minority_optimized" (best hard-case routing). Ignored if --model is set.'
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Explicit joblib path (overrides --model-variant).",
    )
    parser.add_argument(
        "--closeness-threshold",
        type=float,
        default=0.05,
        help="Run top-2 when |CER_2 - CER_1| <= this (default: 0.05).",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=(
            "Min SequenceMatcher ratio to allow token-level fusion; below this, "
            f"return the higher-confidence engine's full text (default: {DEFAULT_SIMILARITY_THRESHOLD})."
        ),
    )
    args = parser.parse_args()

    images = args.image if args.image else DEMO_IMAGES
    model_path = resolve_model_path(args.model, args.model_variant)
    payload = load_router(model_path)
    if args.model is None:
        print(f"Loaded router: {model_path} (variant={args.model_variant})")
    else:
        print(f"Loaded router: {model_path}")
    print(f"closeness_threshold={args.closeness_threshold}")
    print(f"similarity_threshold={args.similarity_threshold}")

    for img in images:
        if not Path(img).is_file():
            print(f"\n=== {img} ===\n  SKIP (missing)")
            continue
        result = route_image(
            img,
            model_path=model_path,
            closeness_threshold=args.closeness_threshold,
            similarity_threshold=args.similarity_threshold,
            payload=payload,
        )
        _print_result(result)


if __name__ == "__main__":
    main()
