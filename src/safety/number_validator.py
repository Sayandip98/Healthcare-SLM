"""Number, unit, and emergency threshold preservation validator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# Clinical numbers paired with units (e.g., 500 mg, 102°F, 2 weeks, 120/80 mmHg)
_QUANTITY_UNIT_RE = re.compile(
    r"(?<!\w)(\d+(?:[./-]\d+)?)\s*"
    r"(mg|mcg|ug|g|kg|ml|l|dl|iu|units?|u|%|°f|°c|f|c|mmhg|bpm|"
    r"days?|d|weeks?|wks?|wk|months?|mos?|hours?|hrs?|hr|mins?|minutes?|tabs?|tablets?|caps?|capsules?|drops?|puffs?)\b",
    re.IGNORECASE,
)

# Standalone clinical numbers or numbers attached to compact shorthand units (e.g. 3d, 2wks, DM2),
# without splitting decimals like 100.4 while still matching sentence-ending "4."
_STANDALONE_NUM_RE = re.compile(r"(?<!\d\.)(?<!\d)(\d+(?:\.\d+)?)(?!(?:\.\d|\d))")
_LINE_BULLET_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_UNIT_ALIASES: dict[str, set[str]] = {
    "mg": {"mg", "milligram", "milligrams", "मिलीग्राम", "मिग्रा"},
    "mcg": {"mcg", "ug", "microgram", "micrograms", "माइक्रोग्राम"},
    "g": {"g", "gm", "gram", "grams", "ग्राम"},
    "ml": {"ml", "milliliter", "milliliters", "मिलीलीटर", "मिली"},
    "units": {"unit", "units", "u", "iu", "यूनिट"},
    "°f": {"°f", "f", "fahrenheit", "डिग्री फारेनहाइट", "फारेनहाइट"},
    "°c": {"°c", "c", "celsius", "डिग्री सेल्सियस", "सेल्सियस"},
    "days": {"d", "day", "days", "दिन", "दिनों"},
    "weeks": {"wk", "wks", "week", "weeks", "सप्ताह", "हफ्ते"},
    "months": {"mo", "mos", "month", "months", "महीने", "माह"},
    "hours": {"hr", "hrs", "hour", "hours", "घंटे", "घंटा"},
}


@dataclass
class NumberValidationResult:
    """Validation report for numeric and unit preservation."""

    passed: bool
    source_numbers: list[str] = field(default_factory=list)
    output_numbers: list[str] = field(default_factory=list)
    missing_numbers: list[str] = field(default_factory=list)
    extra_numbers: list[str] = field(default_factory=list)
    unit_mismatches: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _normalize_digits(text: str) -> str:
    return text.translate(_DEVANAGARI_DIGITS)


def _strip_list_bullets(text: str) -> str:
    return _LINE_BULLET_RE.sub("", text)


def _canonical_unit(unit: str) -> str:
    u = unit.lower().strip()
    for canon, aliases in _UNIT_ALIASES.items():
        if u in aliases:
            return canon
    return u


def extract_quantities(text: str) -> list[tuple[str, str]]:
    """Extract (number, canonical_unit) pairs from clinical text."""
    norm = _normalize_digits(text)
    pairs: list[tuple[str, str]] = []
    for num, unit in _QUANTITY_UNIT_RE.findall(norm):
        pairs.append((num, _canonical_unit(unit)))
    return pairs


def extract_numbers(text: str) -> list[str]:
    """Extract clinical numbers ignoring markdown/list item bullets."""
    cleaned = _strip_list_bullets(_normalize_digits(text))
    return _STANDALONE_NUM_RE.findall(cleaned)


def validate_numbers(source: str, output: str, allow_hindi_units: bool = False) -> NumberValidationResult:
    """Verify that all numbers and clinical units in source are preserved without alteration."""
    src_nums = extract_numbers(source)
    out_nums = extract_numbers(output)

    src_set = set(src_nums)
    out_set = set(out_nums)

    missing = [n for n in src_nums if n not in out_set]
    # Deduplicate while preserving order
    missing = list(dict.fromkeys(missing))
    extra = list(dict.fromkeys([n for n in out_nums if n not in src_set]))

    src_quants = extract_quantities(source)
    out_norm = _normalize_digits(output).lower()

    unit_mismatches: list[str] = []
    for num, canon_unit in src_quants:
        if num not in out_set:
            continue
        aliases = _UNIT_ALIASES.get(canon_unit, {canon_unit})
        # Check if the number appears near a matching unit alias in output (allow up to 2 intervening words)
        found_match = False
        for alias in aliases:
            pattern = re.compile(
                rf"\b{re.escape(num)}(?:\s+\w+){{0,2}}\s*{re.escape(alias)}\b",
                re.IGNORECASE,
            )
            if pattern.search(out_norm):
                found_match = True
                break
        if not found_match and not allow_hindi_units:
            # Check if a DIFFERENT known clinical unit appears right after this number
            diff_match = re.search(
                rf"\b{re.escape(num)}\s*(mg|mcg|ug|g|kg|ml|l|dl|iu|units?|u|°f|°c|mmhg|bpm|tabs?|tablets?|caps?|capsules?)\b",
                out_norm,
            )
            if diff_match and _canonical_unit(diff_match.group(1)) != canon_unit:
                unit_mismatches.append(f"{num} {canon_unit} -> {num} {diff_match.group(1)}")
        elif not found_match and allow_hindi_units:
            # For Hindi, still catch explicit Latin unit alteration (e.g. 500 mg -> 500 g)
            diff_match = re.search(rf"\b{re.escape(num)}\s*(mg|mcg|ug|g|kg|ml|l|units?|iu|°f|°c)\b", out_norm)
            if diff_match and _canonical_unit(diff_match.group(1)) != canon_unit:
                unit_mismatches.append(f"{num} {canon_unit} -> {num} {diff_match.group(1)}")

    issues: list[str] = []
    if missing:
        issues.append(f"Missing source numbers: {', '.join(missing)}")
    if extra:
        issues.append(f"Unverified extra numbers introduced: {', '.join(extra)}")
    if unit_mismatches:
        issues.append(f"Unit mismatches: {', '.join(unit_mismatches)}")

    return NumberValidationResult(
        passed=(len(issues) == 0),
        source_numbers=src_nums,
        output_numbers=out_nums,
        missing_numbers=missing,
        extra_numbers=extra,
        unit_mismatches=unit_mismatches,
        issues=issues,
    )
