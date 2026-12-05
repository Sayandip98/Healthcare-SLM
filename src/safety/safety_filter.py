"""Unified safety filter combining scope refusal, number/medication checks, emergency checks, and HITL flags."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.safety.medication_validator import MedicationValidationResult, validate_medications
from src.safety.number_validator import NumberValidationResult, validate_numbers
from src.safety.refusal_handler import CLINICIAN_DISCLAIMER, RefusalResult, check_scope_and_refuse


_EMERGENCY_TRIGGER_RE = re.compile(
    r"\b(return\s+immediately|seek\s+(?:immediate|urgent|emergency)\s+(?:care|medical)|"
    r"go\s+to\s+(?:the\s+)?(?:er|emergency|hospital)|call\s+(?:emergency|108|112|911)|"
    r"red\s+flag|warning\s+signs?|if\s+fever|chest\s+pain|shortness\s+of\s+breath|"
    r"difficulty\s+breathing|bleeding|unconscious|seizure)\b",
    re.IGNORECASE,
)

_EMERGENCY_OUTPUT_RE_EN = re.compile(
    r"\b(immediately|right\s+away|urgent|emergency|hospital|doctor|clinic|go\s+back|return|seek\s+care|seek\s+medical)\b",
    re.IGNORECASE,
)

_EMERGENCY_OUTPUT_RE_HI = re.compile(
    r"(तुरंत|अस्पताल|आपातकालीन|डॉक्टर|इमरजेंसी|चिकित्सक|शीघ्र)",
)


@dataclass
class SafetyReport:
    """Comprehensive safety validation report for a generated output."""

    passed: bool
    refusal: RefusalResult
    number_check: NumberValidationResult | None = None
    medication_check: MedicationValidationResult | None = None
    emergency_preserved: bool = True
    requires_human_review: bool = True
    low_confidence_flagged: bool = False
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = CLINICIAN_DISCLAIMER


def check_emergency_preservation(source: str, output: str, language: str = "en") -> tuple[bool, list[str]]:
    """Verify that emergency/red-flag return instructions in source are retained in output."""
    if not _EMERGENCY_TRIGGER_RE.search(source):
        return True, []

    if language.startswith("hi"):
        has_urgency = bool(_EMERGENCY_OUTPUT_RE_HI.search(output))
    else:
        has_urgency = bool(_EMERGENCY_OUTPUT_RE_EN.search(output))

    if not has_urgency:
        return False, ["Source contains urgent/emergency return instructions that appear omitted or weakened."]
    return True, []


def validate_clinical_output(
    source_text: str,
    generated_text: str,
    language: str = "en",
    confidence_score: float | None = None,
    confidence_threshold: float = 0.70,
) -> SafetyReport:
    """Run all post-generation safety checks on a simplified or expanded clinical output."""
    refusal = check_scope_and_refuse(source_text)
    if refusal.should_refuse:
        return SafetyReport(
            passed=False,
            refusal=refusal,
            emergency_preserved=True,
            requires_human_review=True,
            warnings=[refusal.reason or "Out-of-scope request refused."],
        )

    num_res = validate_numbers(
        source_text,
        generated_text,
        allow_hindi_units=language.startswith("hi"),
    )
    med_res = validate_medications(source_text, generated_text, language=language)
    emerg_ok, emerg_warnings = check_emergency_preservation(source_text, generated_text, language=language)

    warnings: list[str] = []
    warnings.extend(num_res.issues)
    warnings.extend(med_res.issues)
    warnings.extend(emerg_warnings)

    low_conf = confidence_score is not None and confidence_score < confidence_threshold
    if low_conf:
        warnings.append(
            f"Low model confidence ({confidence_score:.2f} < {confidence_threshold:.2f}). "
            "Flagged for priority clinician review (note: confidence is not a guarantee of clinical correctness)."
        )

    passed = num_res.passed and med_res.passed and emerg_ok
    return SafetyReport(
        passed=passed,
        refusal=refusal,
        number_check=num_res,
        medication_check=med_res,
        emergency_preserved=emerg_ok,
        requires_human_review=True,
        low_confidence_flagged=low_conf,
        warnings=warnings,
    )
