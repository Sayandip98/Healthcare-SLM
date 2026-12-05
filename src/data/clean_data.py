"""Text cleaning, normalization, and deduplication utilities."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, TypeVar

T = TypeVar("T", bound=dict)

_WHITESPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s]+")


def clean_clinical_text(text: str) -> str:
    """Clean control characters and collapse excessive whitespace without altering numbers/units."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_for_dedup(text: str) -> str:
    """Produce canonical lowercased alphanumeric string for duplicate detection."""
    cleaned = clean_clinical_text(text).lower()
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def text_fingerprint(text: str) -> str:
    """Return SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def deduplicate_records(
    records: Iterable[T],
    key_fields: tuple[str, ...],
) -> tuple[list[T], int]:
    """Deduplicate records using normalized concatenation of key_fields."""
    seen: set[str] = set()
    kept: list[T] = []
    removed = 0
    for rec in records:
        combined = " || ".join(str(rec.get(k, "")) for k in key_fields)
        fp = text_fingerprint(combined)
        if fp in seen:
            removed += 1
            continue
        seen.add(fp)
        kept.append(rec)
    return kept, removed
