"""Word Error Rate (WER) via jiwer, cross-checked with rapidfuzz."""

from __future__ import annotations

import warnings

import jiwer
from rapidfuzz.distance import Levenshtein

_CROSSCHECK_TOL = 1e-9


def _rapidfuzz_wer(ground_truth: str, prediction: str) -> float:
    ref_words = ground_truth.split()
    hyp_words = prediction.split()
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    return Levenshtein.distance(ref_words, hyp_words) / len(ref_words)


def calculate_wer(ground_truth: str, prediction: str) -> float:
    """Return WER (word-level edit distance / word count) as a float.

    Primary metric comes from ``jiwer``; ``rapidfuzz`` Levenshtein over word
    tokens is used as a cross-check when the reference has at least one word.
    """
    ground_truth = "" if ground_truth is None else str(ground_truth)
    prediction = "" if prediction is None else str(prediction)

    score = float(jiwer.wer(ground_truth, prediction))

    ref_words = ground_truth.split()
    if len(ref_words) > 0:
        rf_score = _rapidfuzz_wer(ground_truth, prediction)
        if abs(score - rf_score) > _CROSSCHECK_TOL:
            warnings.warn(
                f"WER mismatch: jiwer={score!r} rapidfuzz={rf_score!r} "
                f"for gt={ground_truth!r} pred={prediction!r}",
                RuntimeWarning,
                stacklevel=2,
            )

    return score
