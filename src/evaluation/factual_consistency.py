"""Factual consistency checking for simplified clinical instructions."""

from __future__ import annotations

import re
from typing import Any

from src.safety.medication_validator import validate_medications
from src.safety.number_validator import validate_numbers


_CLINICAL_TERMS = {
    "antibiotic", "insulin", "steroid", "surgery", "chemotherapy", "dialysis",
    "stroke", "heart attack", "cancer", "fracture", "sepsis", "pregnancy",
    "bleeding", "allergy", "hypertension", "diabetes", "asthma", "tuberculosis",
}


def check_factual_consistency(
    source_instruction: str,
    generated_text: str,
    language: str = "en",
) -> dict[str, Any]:
    """Return factual consistency assessment: True iff no unsupported clinical facts are added."""
    num_res = validate_numbers(
        source_instruction,
        generated_text,
        allow_hindi_units=language.startswith("hi"),
    )
    med_res = validate_medications(source_instruction, generated_text, language=language)

    unsupported_claims: list[str] = []
    if num_res.extra_numbers:
        unsupported_claims.append(f"Unsupported numbers: {num_res.extra_numbers}")
    if num_res.unit_mismatches:
        unsupported_claims.append(f"Altered units: {num_res.unit_mismatches}")
    if med_res.hallucinated_medications:
        unsupported_claims.append(f"Unsupported medications: {med_res.hallucinated_medications}")

    # Check if major clinical nouns appear in English output without source grounding
    if not language.startswith("hi"):
        src_l = source_instruction.lower()
        out_l = generated_text.lower()
        for term in _CLINICAL_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", out_l) and not re.search(rf"\b{re.escape(term)}\b", src_l):
                # Allow benign synonym expansions (e.g., DM2 -> diabetes, HTN -> blood pressure, TKR -> surgery)
                if term == "diabetes" and ("dm" in src_l or "sugar" in src_l):
                    continue
                if term == "hypertension" and "htn" in src_l:
                    continue
                if term == "surgery" and any(k in src_l for k in ("s/p", "lscs", "tkr", "post-op", "appendicectomy", "cholecystectomy", "cataract")):
                    continue
                if term == "tuberculosis" and any(k in src_l for k in ("tb", "att", "ntep")):
                    continue
                if term == "bleeding" and any(k in src_l for k in ("bleed", "hemorrhag", "blood")):
                    continue
                if term == "stroke" and "cva" in src_l:
                    continue
                unsupported_claims.append(f"Unverified clinical term introduced: {term}")

    consistent = len(unsupported_claims) == 0
    return {
        "factually_consistent": consistent,
        "unsupported_claims": unsupported_claims,
    }
