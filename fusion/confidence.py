"""Pairwise OCR fusion by token alignment + confidence."""

from __future__ import annotations

import difflib
from typing import Any, Sequence

# (token_a|None, conf_a|None, token_b|None, conf_b|None)
AlignedPair = tuple[str | None, float | None, str | None, float | None]

DEFAULT_SIMILARITY_THRESHOLD = 0.6


def _tokenize(text: str) -> list[str]:
    return text.split()


def _as_conf(confidence: float | None) -> float:
    """Normalize missing confidence to 0 so the other side wins on disagreement."""
    if confidence is None:
        return 0.0
    return float(confidence)


def text_similarity(text_a: str, text_b: str) -> float:
    """Token-level ``SequenceMatcher`` ratio (0 = unrelated, 1 = identical).

    Uses whitespace tokens so structurally dissimilar OCR strings (different
    word counts / barely overlapping vocabulary) score low even when they
    share many characters — the char-level ratio falsely scored
    ``Pacmillan al theguers`` vs ``Macmillan at the game .`` at ~0.73.
    """
    return difflib.SequenceMatcher(
        None,
        _tokenize(text_a or ""),
        _tokenize(text_b or ""),
        autojunk=False,
    ).ratio()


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


def _sides_from_pairs(
    aligned_pairs: Sequence[AlignedPair],
) -> tuple[str, float | None, str, float | None]:
    """Rebuild full texts + document confidences from aligned pairs."""
    toks_a: list[str] = []
    toks_b: list[str] = []
    conf_a: float | None = None
    conf_b: float | None = None
    for tok_a, ca, tok_b, cb in aligned_pairs:
        if tok_a is not None:
            toks_a.append(tok_a)
            if conf_a is None and ca is not None:
                conf_a = float(ca)
        if tok_b is not None:
            toks_b.append(tok_b)
            if conf_b is None and cb is not None:
                conf_b = float(cb)
    return " ".join(toks_a), conf_a, " ".join(toks_b), conf_b


def _token_level_fuse(aligned_pairs: Sequence[AlignedPair]) -> str:
    """Keep agreements; on disagreement take the higher-confidence token."""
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


def fuse_by_confidence(
    aligned_pairs: Sequence[AlignedPair],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    text_a: str | None = None,
    conf_a: float | None = None,
    text_b: str | None = None,
    conf_b: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Fuse aligned pairs, with a similarity guard against incoherent blends.

    1. Compute token-level ``SequenceMatcher.ratio`` on the two full strings.
    2. If similarity >= ``similarity_threshold``, do token-level fusion.
    3. If similarity is below the threshold, skip blending and return the full
       text from the higher-confidence engine (document-level takeover).

    Prefer passing the original ``text_*`` / ``conf_*`` so fallback returns the
    engine string unchanged (not a whitespace-rejoined reconstruction).

    Returns ``(text, info)`` where ``info`` has ``similarity``, ``mode``
    (``token_fuse`` | ``confidence_fallback``), and ``winner`` (``a`` | ``b`` | ``mixed``).
    """
    side_a, side_ca, side_b, side_cb = _sides_from_pairs(aligned_pairs)
    if text_a is None:
        text_a = side_a
    if text_b is None:
        text_b = side_b
    if conf_a is None:
        conf_a = side_ca
    if conf_b is None:
        conf_b = side_cb

    sim = text_similarity(text_a, text_b)
    ca = _as_conf(conf_a)
    cb = _as_conf(conf_b)

    if sim < similarity_threshold:
        if ca >= cb:
            text, winner = text_a, "a"
        else:
            text, winner = text_b, "b"
        info = {
            "similarity": sim,
            "similarity_threshold": similarity_threshold,
            "mode": "confidence_fallback",
            "winner": winner,
        }
        return text, info

    text = _token_level_fuse(aligned_pairs)
    info = {
        "similarity": sim,
        "similarity_threshold": similarity_threshold,
        "mode": "token_fuse",
        "winner": "mixed" if text not in (text_a, text_b) else ("a" if text == text_a else "b"),
    }
    return text, info


if __name__ == "__main__":
    # Similar strings → token fuse
    pairs = align_outputs("the quick brown fox", 80.0, "the quiet brown box", 60.0)
    text, info = fuse_by_confidence(pairs)
    print("similar:", text, info)

    # Dissimilar strings → confidence fallback (higher conf = 80 side)
    pairs2 = align_outputs("Pacmillan al theguers", 84.1, "Macmillan at the game .", 76.9)
    text2, info2 = fuse_by_confidence(pairs2)
    print("dissimilar:", text2, info2)
