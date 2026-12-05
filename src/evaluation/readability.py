"""Readability scoring for English (Flesch-Kincaid Grade Level) and structural stats for Hindi."""

from __future__ import annotations

import re
from typing import Any

import textstat


def english_readability(text: str) -> dict[str, float]:
    """Compute Flesch-Kincaid Grade Level and Flesch Reading Ease for English text.

    Flesch-Kincaid Grade Level directly estimates the US school grade needed to understand
    the text: Grade 6.5 - 8.5 corresponds to a 12 to 14-year-old reading level.
    """
    if not text or not text.strip():
        return {"fk_grade": 0.0, "flesch_reading_ease": 0.0, "word_count": 0.0}
    return {
        "fk_grade": round(float(textstat.flesch_kincaid_grade(text)), 2),
        "flesch_reading_ease": round(float(textstat.flesch_reading_ease(text)), 2),
        "word_count": float(len(text.split())),
    }


def hindi_structural_stats(text: str) -> dict[str, Any]:
    """Compute transparent surface statistics for Hindi without misapplying English formulas.

    English syllable-based readability formulas (Flesch-Kincaid) are NOT validated for
    Devanagari Hindi. Instead we report average sentence length, word count, and Devanagari
    script coverage alongside human-verified target alignment.
    """
    if not text or not text.strip():
        return {"word_count": 0, "sentence_count": 0, "avg_words_per_sentence": 0.0, "devanagari_ratio": 0.0}

    words = text.split()
    sentences = [s.strip() for s in re.split(r"[।.!?]+", text) if s.strip()]
    alpha_chars = [c for c in text if not c.isspace()]
    devanagari_chars = [c for c in alpha_chars if "\u0900" <= c <= "\u097F"]
    return {
        "word_count": len(words),
        "sentence_count": max(1, len(sentences)),
        "avg_words_per_sentence": round(len(words) / max(1, len(sentences)), 2),
        "devanagari_ratio": round(len(devanagari_chars) / max(1, len(alpha_chars)), 3),
    }
