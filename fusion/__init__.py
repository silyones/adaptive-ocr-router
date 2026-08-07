"""Fusion helpers for combining multi-engine OCR outputs."""

from fusion.confidence import (
    DEFAULT_SIMILARITY_THRESHOLD,
    align_outputs,
    fuse_by_confidence,
    text_similarity,
)
from fusion.voting import majority_vote

__all__ = [
    "DEFAULT_SIMILARITY_THRESHOLD",
    "align_outputs",
    "fuse_by_confidence",
    "majority_vote",
    "text_similarity",
]
