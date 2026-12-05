"""Shared normalization and metric calculation helpers."""

from __future__ import annotations

import re
import string
from typing import Iterable


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_text(text: str) -> str:
    """Normalize text for fair exact-match comparison (lowercase, strip punctuation/whitespace)."""
    cleaned = text.strip().lower().translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", cleaned).strip()


def exact_match(prediction: str, reference: str, normalize: bool = True) -> bool:
    """Return True if prediction matches reference."""
    if normalize:
        return normalize_text(prediction) == normalize_text(reference)
    return prediction.strip() == reference.strip()


def compute_exact_match_accuracy(
    predictions: Iterable[str],
    references: Iterable[str],
    normalize: bool = True,
) -> float:
    """Compute exact-match accuracy across prediction/reference pairs."""
    preds = list(predictions)
    refs = list(references)
    if not preds or len(preds) != len(refs):
        return 0.0
    matches = sum(1 for p, r in zip(preds, refs) if exact_match(p, r, normalize=normalize))
    return matches / len(preds)


def token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-words token F1 score between normalized prediction and reference."""
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common: dict[str, int] = {}
    for tok in pred_tokens:
        common[tok] = common.get(tok, 0) + 1
    overlap = 0
    for tok in ref_tokens:
        if common.get(tok, 0) > 0:
            overlap += 1
            common[tok] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)
