"""Debug the 17 token_fuse rows with fused CER=1.0 from fusion_evaluation.csv.

Re-runs the router pipeline for each row and prints ground truth, per-engine
raw outputs + CER (before fusion), and fused output + CER. Summarizes whether
inputs were already garbage (both engines CER > 0.8) or fusion wrecked a
decent engine (at least one engine CER < 0.5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.cer import calculate_cer  # noqa: E402
from router.evaluate_fusion import CUSTOM_GT, CUSTOM_IMAGES, _resolve_image  # noqa: E402
from router.router import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    load_router,
    route_image,
)

DEFAULT_EVAL = ROOT / "results" / "fusion_evaluation.csv"


def _load_gt_map() -> dict[str, str]:
    gt = pd.read_csv(CUSTOM_GT)
    out: dict[str, str] = {}
    for _, row in gt.iterrows():
        key = str(row["image_path"]).replace("\\", "/")
        out[key] = str(row["text"])
        out[Path(key).name] = str(row["text"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect token_fuse failures (fused CER=1.0)."
    )
    parser.add_argument("--eval-csv", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--closeness-threshold", type=float, default=0.05)
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
    )
    args = parser.parse_args()

    df = pd.read_csv(args.eval_csv)
    fail = df[
        (df["fuse_mode"] == "token_fuse") & (df["fused_cer"] >= 1.0 - 1e-9)
    ].copy()
    print(f"token_fuse rows with fused CER=1.0: {len(fail)}")
    if fail.empty:
        return

    payload = load_router(args.model)
    gt_map = _load_gt_map()

    both_garbage = 0  # both engines CER > 0.8
    had_decent = 0  # at least one engine CER < 0.5
    neither_bucket = 0  # e.g. mid-range CERs

    for i, row in enumerate(fail.itertuples(index=False), start=1):
        rel = str(row.image_path)
        image_path = _resolve_image(rel)
        gt = gt_map.get(rel.replace("\\", "/")) or gt_map.get(image_path.name)
        if gt is None:
            print(f"\n=== [{i}] {rel} ===\n  SKIP: no ground truth")
            continue

        result = route_image(
            image_path,
            closeness_threshold=args.closeness_threshold,
            similarity_threshold=args.similarity_threshold,
            payload=payload,
        )
        engines = result["engine_outputs"]
        fused = result["text"] or ""
        fused_cer = float(calculate_cer(gt, fused))
        fuse_mode = (result.get("fuse_info") or {}).get("mode")
        sim = (result.get("fuse_info") or {}).get("similarity")

        engine_cers: list[float] = []
        print(f"\n=== [{i}/{len(fail)}] {rel} ===")
        print(f"  GT     : {gt!r}")
        print(f"  chosen : {', '.join(result['chosen_engines'])}")
        print(f"  fuse   : mode={fuse_mode} similarity={sim}")
        for eo in engines:
            text = eo.get("text") or ""
            cer = float(calculate_cer(gt, text))
            engine_cers.append(cer)
            conf = eo.get("confidence")
            conf_s = f"{conf:.1f}" if isinstance(conf, (int, float)) else str(conf)
            print(
                f"  [{eo['engine']}] conf={conf_s} CER={cer:.4f}  "
                f"raw={text!r}"
            )
        print(f"  [fused] CER={fused_cer:.4f}  text={fused!r}")

        if len(engine_cers) >= 2 and all(c > 0.8 for c in engine_cers):
            both_garbage += 1
            tag = "BOTH_GARBAGE (both CER > 0.8)"
        elif any(c < 0.5 for c in engine_cers):
            had_decent += 1
            tag = "HAD_DECENT (at least one CER < 0.5) — fusion may have wrecked it"
        else:
            neither_bucket += 1
            tag = "MID (neither both>0.8 nor any<0.5)"
        print(f"  verdict: {tag}")

    n = len(fail)
    print("\n=== Summary ===")
    print(f"  n token_fuse CER=1.0     : {n}")
    print(
        f"  both engines CER > 0.8   : {both_garbage}/{n} "
        f"({100.0 * both_garbage / n:.1f}%) -- inputs already garbage"
    )
    print(
        f"  at least one CER < 0.5   : {had_decent}/{n} "
        f"({100.0 * had_decent / n:.1f}%) -- fusion may have wrecked decent output"
    )
    print(
        f"  neither bucket           : {neither_bucket}/{n} "
        f"({100.0 * neither_bucket / n:.1f}%)"
    )


if __name__ == "__main__":
    main()
