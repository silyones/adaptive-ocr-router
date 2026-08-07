"""Majority-vote fusion across 3+ OCR engine outputs."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fusion.confidence import _as_conf, _tokenize  # noqa: E402

# Column cell: (token|None, confidence)
Cell = tuple[str | None, float]


def _column_rep(column: list[Cell]) -> str:
    """Representative token for aligning the next sequence (first non-None)."""
    for tok, _ in column:
        if tok is not None:
            return tok
    return ""


def _align_tokens_to_columns(
    columns: list[list[Cell]],
    tokens: list[str],
    confidence: float,
) -> list[list[Cell]]:
    """Merge one engine's tokens into existing columns via SequenceMatcher."""
    import difflib

    rep = [_column_rep(col) for col in columns]
    matcher = difflib.SequenceMatcher(a=rep, b=tokens, autojunk=False)
    new_columns: list[list[Cell]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ic, it in zip(range(i1, i2), range(j1, j2)):
                col = list(columns[ic])
                col.append((tokens[it], confidence))
                new_columns.append(col)
        elif tag == "replace":
            span_c = list(range(i1, i2))
            span_t = list(range(j1, j2))
            n = max(len(span_c), len(span_t))
            n_engines = len(columns[0]) if columns else 0
            for k in range(n):
                if k < len(span_c):
                    col = list(columns[span_c[k]])
                else:
                    col = [(None, 0.0)] * n_engines
                if k < len(span_t):
                    col.append((tokens[span_t[k]], confidence))
                else:
                    col.append((None, 0.0))
                new_columns.append(col)
        elif tag == "delete":
            for ic in range(i1, i2):
                col = list(columns[ic])
                col.append((None, 0.0))
                new_columns.append(col)
        elif tag == "insert":
            n_engines = len(columns[0]) if columns else 0
            for it in range(j1, j2):
                col = [(None, 0.0)] * n_engines
                col.append((tokens[it], confidence))
                new_columns.append(col)

    return new_columns


def _vote_column(column: list[Cell]) -> str | None:
    """Pick token with most agreement; break ties by max confidence among voters."""
    counts: dict[str, int] = defaultdict(int)
    best_conf: dict[str, float] = defaultdict(float)
    for tok, conf in column:
        if tok is None:
            continue
        counts[tok] += 1
        best_conf[tok] = max(best_conf[tok], conf)

    if not counts:
        return None

    max_count = max(counts.values())
    candidates = [t for t, c in counts.items() if c == max_count]
    if len(candidates) == 1:
        return candidates[0]
    return max(candidates, key=lambda t: best_conf[t])


def majority_vote(
    outputs: list[dict[str, Any]],
    similarity_threshold: float | None = None,
) -> str:
    """Align 3+ engine outputs and pick the majority token per position.

    Each item must be ``{"text": str, "confidence": float | None}``.
    Ties (equal vote counts) break by the highest confidence among engines
    that proposed that token.
    """
    if not outputs:
        return ""
    if len(outputs) == 1:
        return str(outputs[0].get("text") or "").strip()
    if len(outputs) == 2:
        # Fall back to confidence fusion for the pairwise case.
        from fusion.confidence import (
            DEFAULT_SIMILARITY_THRESHOLD,
            align_outputs,
            fuse_by_confidence,
        )

        a, b = outputs[0], outputs[1]
        pairs = align_outputs(
            str(a.get("text") or ""),
            a.get("confidence"),
            str(b.get("text") or ""),
            b.get("confidence"),
        )
        text, _info = fuse_by_confidence(
            pairs,
            similarity_threshold=similarity_threshold
            if similarity_threshold is not None
            else DEFAULT_SIMILARITY_THRESHOLD,
            text_a=str(a.get("text") or ""),
            conf_a=a.get("confidence"),
            text_b=str(b.get("text") or ""),
            conf_b=b.get("confidence"),
        )
        return text

    token_lists = [_tokenize(str(o.get("text") or "")) for o in outputs]
    confs = [_as_conf(o.get("confidence")) for o in outputs]

    # Seed columns from the first engine.
    columns: list[list[Cell]] = [
        [(tok, confs[0])] for tok in token_lists[0]
    ]
    # Empty first engine: seed from the first non-empty output.
    if not columns:
        for i, toks in enumerate(token_lists):
            if toks:
                columns = [[(tok, confs[i])] for tok in toks]
                # Pad missing earlier engines as None so indices stay consistent.
                for col in columns:
                    for _ in range(i):
                        col.insert(0, (None, 0.0))
                start = i + 1
                break
        else:
            return ""
    else:
        start = 1

    for i in range(start, len(token_lists)):
        columns = _align_tokens_to_columns(columns, token_lists[i], confs[i])

    voted = [_vote_column(col) for col in columns]
    return " ".join(t for t in voted if t is not None)


if __name__ == "__main__":
    outs = [
        {"text": "the quick brown fox", "confidence": 70.0},
        {"text": "the quiet brown fox", "confidence": 80.0},
        {"text": "the quick brown box", "confidence": 60.0},
    ]
    print(majority_vote(outs))
