"""Omission rate evaluation: detect dropped doses, medications, frequencies, or emergency rules."""

from __future__ import annotations

from typing import Any

from src.safety.medication_validator import validate_medications
from src.safety.number_validator import validate_numbers
from src.safety.safety_filter import check_emergency_preservation


def check_omissions(
    source_instruction: str,
    generated_text: str,
    language: str = "en",
) -> dict[str, Any]:
    """Detect omissions of critical clinical content (numbers, meds, frequencies, emergencies)."""
    num_res = validate_numbers(
        source_instruction,
        generated_text,
        allow_hindi_units=language.startswith("hi"),
    )
    med_res = validate_medications(source_instruction, generated_text, language=language)
    emerg_ok, emerg_warnings = check_emergency_preservation(source_instruction, generated_text, language=language)

    omissions: list[str] = []
    if num_res.missing_numbers:
        omissions.append(f"Omitted numbers: {num_res.missing_numbers}")
    if med_res.missing_medications:
        omissions.append(f"Omitted medications: {med_res.missing_medications}")
    if med_res.frequency_mismatches:
        omissions.extend(med_res.frequency_mismatches)
    if not emerg_ok:
        omissions.extend(emerg_warnings)

    return {
        "has_omission": len(omissions) > 0,
        "omissions": omissions,
        "numbers_preserved": len(num_res.missing_numbers) == 0 and len(num_res.unit_mismatches) == 0,
        "medications_preserved": len(med_res.missing_medications) == 0 and len(med_res.frequency_mismatches) == 0,
        "emergency_preserved": emerg_ok,
    }
