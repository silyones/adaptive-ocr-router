"""Character Error Rate (CER) via jiwer, cross-checked with rapidfuzz."""

from __future__ import annotations

import warnings

import jiwer
from rapidfuzz.distance import Levenshtein

_CROSSCHECK_TOL = 1e-9


def _rapidfuzz_cer(ground_truth: str, prediction: str) -> float:
    if len(ground_truth) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return Levenshtein.distance(ground_truth, prediction) / len(ground_truth)


def calculate_cer(ground_truth: str, prediction: str) -> float:
    """Return CER (edit distance / len(ground_truth)) as a float.

    Primary metric comes from ``jiwer``; ``rapidfuzz`` Levenshtein is used as
    a cross-check when the reference is non-empty.
    """
    ground_truth = "" if ground_truth is None else str(ground_truth)
    prediction = "" if prediction is None else str(prediction)

    score = float(jiwer.cer(ground_truth, prediction))

    if len(ground_truth) > 0:
        rf_score = _rapidfuzz_cer(ground_truth, prediction)
        if abs(score - rf_score) > _CROSSCHECK_TOL:
            warnings.warn(
                f"CER mismatch: jiwer={score!r} rapidfuzz={rf_score!r} "
                f"for gt={ground_truth!r} pred={prediction!r}",
                RuntimeWarning,
                stacklevel=2,
            )

    return score
