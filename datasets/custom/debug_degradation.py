"""Debug multi-severity degradations: visual grids + TrOCR CER-vs-severity table.

Applies mild/moderate/severe variants on the fly for N random IAM bases so you
can inspect the trend before a full custom dataset rebuild.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_AUGMENT_PATH = Path(__file__).resolve().parent / "augment_iam.py"
_spec = importlib.util.spec_from_file_location("augment_iam", _AUGMENT_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_AUGMENT_PATH}")
_augment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_augment)

IAM_DIR = _augment.IAM_DIR
IAM_GT = _augment.IAM_GT
DEGRADATION_TYPES = _augment.DEGRADATION_TYPES
SEVERITIES = _augment.SEVERITIES
_load_bgr = _augment._load_bgr
apply_variant = _augment.apply_variant
variant_key = _augment.variant_key
write_preview_grid = _augment.write_preview_grid
BLUR_PARAMS = _augment.BLUR_PARAMS
NOISE_PARAMS = _augment.NOISE_PARAMS
LIGHTING_PARAMS = _augment.LIGHTING_PARAMS
SKEW_PARAMS = _augment.SKEW_PARAMS
DOWNSCALE_PARAMS = _augment.DOWNSCALE_PARAMS
JPEG_PARAMS = _augment.JPEG_PARAMS

from evaluation.cer import calculate_cer  # noqa: E402
from models.trocr import run_trocr  # noqa: E402

DEFAULT_OUT_DIR = ROOT / "results"


def _pick_bases(n: int, seed: int, source_limit: int | None) -> list[tuple[str, str, Path]]:
    """Return list of (base, text, iam_image_path)."""
    gt = pd.read_csv(IAM_GT)
    if source_limit is not None:
        gt = gt.head(source_limit)
    rows: list[tuple[str, str, Path]] = []
    for _, row in gt.iterrows():
        rel = str(row["image_path"])
        path = IAM_DIR / rel
        if not path.exists():
            continue
        rows.append((Path(rel).stem, str(row["text"]), path))
    rng = np.random.default_rng(seed)
    if len(rows) <= n:
        return rows
    idx = rng.choice(len(rows), size=n, replace=False)
    return [rows[i] for i in sorted(idx.tolist())]


def _print_param_catalog() -> None:
    print("=== Degradation parameter catalog ===")
    for sev in SEVERITIES:
        print(f"\n[{sev}]")
        print(f"  blur:      {BLUR_PARAMS[sev]}")
        print(f"  noise:     {NOISE_PARAMS[sev]}")
        print(f"  lighting:  alpha={LIGHTING_PARAMS[sev]['alpha']} beta={LIGHTING_PARAMS[sev]['beta']}")
        print(f"  skew:      +/-{SKEW_PARAMS[sev]} deg (PIL expand=True)")
        print(f"  downscale: scale={DOWNSCALE_PARAMS[sev]}")
        print(f"  jpeg:      quality={JPEG_PARAMS[sev]['quality']}")


def debug_degradation(
    *,
    n_samples: int = 5,
    pick_seed: int = 0,
    augment_seed: int = 42,
    source_limit: int | None = 300,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> None:
    if not IAM_GT.exists():
        raise FileNotFoundError(f"Missing {IAM_GT}")

    samples = _pick_bases(n_samples, pick_seed, source_limit)
    print(f"Selected {len(samples)} bases (pick_seed={pick_seed}): {[b for b, _, _ in samples]}")
    _print_param_catalog()

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(augment_seed)

    cer_table: dict[str, dict[str, list[float]]] = {
        dtype: {sev: [] for sev in SEVERITIES} for dtype in DEGRADATION_TYPES
    }
    original_cers: list[float] = []
    combined_samples: list[tuple[np.ndarray, dict[str, np.ndarray], str]] = []

    print("\n=== Per-sample TrOCR CER ===")
    for base, text, src_path in samples:
        original = _load_bgr(src_path)
        orig_pred = run_trocr(str(src_path)).get("text") or ""
        orig_cer = float(calculate_cer(text, orig_pred))
        original_cers.append(orig_cer)

        print(f"\n--- {base} ---")
        print(f"  GT: {text!r}")
        print(f"  original  CER={orig_cer:.4f}  pred={orig_pred!r}")

        severe_variants: dict[str, np.ndarray] = {}
        blur_sweep: dict[str, np.ndarray] = {}

        for dtype in DEGRADATION_TYPES:
            for severity in SEVERITIES:
                degraded, params = apply_variant(dtype, severity, original, rng)
                key = variant_key(dtype, severity)
                tmp_path = out_dir / f"_tmp_{base}_{key}.png"
                if not cv2.imwrite(str(tmp_path), degraded):
                    raise RuntimeError(f"Failed to write {tmp_path}")
                try:
                    pred = run_trocr(str(tmp_path)).get("text") or ""
                finally:
                    tmp_path.unlink(missing_ok=True)

                cer = float(calculate_cer(text, pred))
                cer_table[dtype][severity].append(cer)
                print(
                    f"  {key:<22} CER={cer:.4f} (d={cer - orig_cer:+.4f})  "
                    f"pred={pred!r}  params={params}"
                )

                if severity == "severe":
                    severe_variants[key] = degraded
                if dtype == "blur":
                    blur_sweep[key] = degraded

        write_preview_grid(
            [(original, severe_variants, f"{base}: severe of each type")],
            out_dir / f"degradation_debug_{base}_severe.png",
        )
        write_preview_grid(
            [(original, blur_sweep, f"{base}: blur severity sweep")],
            out_dir / f"degradation_debug_{base}_blur_sweep.png",
            labels=["original", *[variant_key("blur", s) for s in SEVERITIES]],
        )
        combined_samples.append((original, severe_variants, f"{base}: {text}"))

    combined = write_preview_grid(
        combined_samples, out_dir / "degradation_debug_grid.png"
    )
    print(f"\nWrote combined severe grid: {combined}")

    print("\n=== CER vs severity (mean over samples) ===")
    print(f"{'type':<12} {'original':>10}", end="")
    for sev in SEVERITIES:
        print(f" {sev:>10}", end="")
    print("  trend")
    print("-" * 72)

    orig_mean = float(np.mean(original_cers)) if original_cers else float("nan")
    for dtype in DEGRADATION_TYPES:
        print(f"{dtype:<12} {orig_mean:>10.4f}", end="")
        means = []
        for sev in SEVERITIES:
            vals = cer_table[dtype][sev]
            m = float(np.mean(vals)) if vals else float("nan")
            means.append(m)
            print(f" {m:>10.4f}", end="")
        if len(means) >= 2 and means[-1] > means[0] + 0.02:
            trend = "  CER rises with severity"
        elif len(means) >= 2 and abs(means[-1] - means[0]) <= 0.02:
            trend = "  flat (TrOCR mostly ignores)"
        else:
            trend = "  mixed/unclear"
        print(trend)

    print("\n=== Harder-than-original counts (per type x severity) ===")
    print(f"{'type':<12}", end="")
    for sev in SEVERITIES:
        print(f" {sev:>10}", end="")
    print()
    for dtype in DEGRADATION_TYPES:
        print(f"{dtype:<12}", end="")
        for sev in SEVERITIES:
            vals = cer_table[dtype][sev]
            harder = sum(1 for i, c in enumerate(vals) if c > original_cers[i] + 1e-9)
            print(f" {harder:>4}/{len(vals):<5}", end="")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debug multi-severity degradation strength vs TrOCR."
    )
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--pick-seed", type=int, default=0)
    parser.add_argument("--augment-seed", type=int, default=42)
    parser.add_argument(
        "--source-limit",
        type=int,
        default=300,
        help="Pool of IAM rows to sample from (default: 300).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    debug_degradation(
        n_samples=args.n_samples,
        pick_seed=args.pick_seed,
        augment_seed=args.augment_seed,
        source_limit=args.source_limit,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
