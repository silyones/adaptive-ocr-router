"""Unit tests for CER / WER helpers."""

from __future__ import annotations

import pytest

from evaluation.cer import calculate_cer
from evaluation.wer import calculate_wer


@pytest.mark.parametrize(
    ("ground_truth", "prediction", "expected"),
    [
        ("hello", "hello", 0.0),
        ("kitten", "sitting", 3 / 6),  # 3 edits / 6 chars
        ("a", "b", 1.0),
        ("hello world", "hello word", 1 / 11),
        ("", "", 0.0),
    ],
)
def test_calculate_cer(ground_truth: str, prediction: str, expected: float) -> None:
    assert calculate_cer(ground_truth, prediction) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("ground_truth", "prediction", "expected"),
    [
        ("hello world", "hello world", 0.0),
        ("hello world", "hello word", 0.5),  # 1 substitution / 2 words
        ("one two", "one two three", 0.5),  # 1 insertion / 2 words
        ("cat", "dog", 1.0),
        ("", "", 0.0),
    ],
)
def test_calculate_wer(ground_truth: str, prediction: str, expected: float) -> None:
    assert calculate_wer(ground_truth, prediction) == pytest.approx(expected)


def test_cer_worse_when_more_character_errors() -> None:
    assert calculate_cer("abcdef", "abcdef") < calculate_cer("abcdef", "abXXef")


def test_wer_worse_when_more_word_errors() -> None:
    assert calculate_wer("a b c", "a b c") < calculate_wer("a b c", "a x y")
