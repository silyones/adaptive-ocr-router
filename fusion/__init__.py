"""Fusion helpers for combining multi-engine OCR outputs."""

from fusion.confidence import align_outputs, fuse_by_confidence
from fusion.voting import majority_vote

__all__ = ["align_outputs", "fuse_by_confidence", "majority_vote"]
