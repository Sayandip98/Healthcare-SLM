"""Hallucination rate evaluation (headline safety metric)."""

from __future__ import annotations

from typing import Any

from src.evaluation.factual_consistency import check_factual_consistency


def check_hallucination(
    source_instruction: str,
    generated_text: str,
    language: str = "en",
) -> dict[str, Any]:
    """Return True if the output fabricates clinical facts, doses, units, or medications."""
    fc = check_factual_consistency(source_instruction, generated_text, language=language)
    return {
        "has_hallucination": not fc["factually_consistent"],
        "hallucination_details": fc["unsupported_claims"],
    }
