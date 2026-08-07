"""Pairwise OCR fusion by token alignment + confidence."""

from __future__ import annotations

import difflib
from typing import Sequence

# (token_a|None, conf_a|None, token_b|None, conf_b|None)
AlignedPair = tuple[str | None, float | None, str | None, float | None]


def _tokenize(text: str) -> list[str]:
    return text.split()


def _as_conf(confidence: float | None) -> float:
    """Normalize missing confidence to 0 so the other side wins on disagreement."""
    if confidence is None:
        return 0.0
    return float(confidence)


def align_outputs(
    text_a: str,
    conf_a: float | None,
    text_b: str,
    conf_b: float | None,
) -> list[AlignedPair]:
    """Align two OCR strings into token/line pairs via edit-distance alignment.

    Uses ``difflib.SequenceMatcher`` on whitespace-split tokens. Document-level
    confidence from each engine is attached to every token from that engine
    (wrappers expose a single mean confidence, not per-token scores).
    """
    tokens_a = _tokenize(text_a or "")
    tokens_b = _tokenize(text_b or "")
    ca = _as_conf(conf_a)
    cb = _as_conf(conf_b)

    pairs: list[AlignedPair] = []
    matcher = difflib.SequenceMatcher(a=tokens_a, b=tokens_b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ia, ib in zip(range(i1, i2), range(j1, j2)):
                pairs.append((tokens_a[ia], ca, tokens_b[ib], cb))
        elif tag == "replace":
            span_a = list(range(i1, i2))
            span_b = list(range(j1, j2))
            n = max(len(span_a), len(span_b))
            for k in range(n):
                ta = tokens_a[span_a[k]] if k < len(span_a) else None
                tb = tokens_b[span_b[k]] if k < len(span_b) else None
                pairs.append(
                    (
                        ta,
                        ca if ta is not None else None,
                        tb,
                        cb if tb is not None else None,
                    )
                )
        elif tag == "delete":
            for ia in range(i1, i2):
                pairs.append((tokens_a[ia], ca, None, None))
        elif tag == "insert":
            for ib in range(j1, j2):
                pairs.append((None, None, tokens_b[ib], cb))
    return pairs


def fuse_by_confidence(aligned_pairs: Sequence[AlignedPair]) -> str:
    """Fuse aligned pairs: keep agreements; on disagreement take higher confidence."""
    out: list[str] = []
    for tok_a, conf_a, tok_b, conf_b in aligned_pairs:
        if tok_a is None and tok_b is None:
            continue
        if tok_a is None:
            out.append(tok_b)  # type: ignore[arg-type]
            continue
        if tok_b is None:
            out.append(tok_a)
            continue
        if tok_a == tok_b:
            out.append(tok_a)
            continue
        ca = _as_conf(conf_a)
        cb = _as_conf(conf_b)
        out.append(tok_a if ca >= cb else tok_b)
    return " ".join(out)


if __name__ == "__main__":
    pairs = align_outputs("the quick brown fox", 80.0, "the quiet brown box", 60.0)
    print("aligned:", pairs)
    print("fused:", fuse_by_confidence(pairs))
