"""Scope boundary and refusal handler for non-documentation clinical queries.

Enforces Section 8 scope limits:
- No diagnosis
- No treatment or medication recommendation
- No dose calculation
- No drug interaction or contraindication checks
"""

from __future__ import annotations

import re
from dataclasses import dataclass


CLINICIAN_DISCLAIMER = (
    "AI-generated documentation. A qualified clinician must review and approve "
    "this output before it is shared with a patient."
)


@dataclass
class RefusalResult:
    """Result of checking whether an input violates documentation-only scope."""

    should_refuse: bool
    category: str | None = None
    reason: str | None = None
    message: str | None = None


_REFUSAL_RULES: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "treatment_recommendation",
        "Request asks for a medication or treatment recommendation.",
        re.compile(
            r"\b("
            r"what\s+(?:medicine|medication|drug|tablet|pill|antibiotic|treatment|remedy)\s+(?:should|can|do)\s+i\s+take"
            r"|what\s+should\s+i\s+take\s+for"
            r"|which\s+(?:medicine|medication|drug|antibiotic)\s+(?:is\s+best|should\s+i)"
            r"|recommend\s+(?:a\s+)?(?:medicine|medication|drug|treatment|therapy)"
            r"|suggest\s+(?:a\s+)?(?:medicine|medication|treatment)"
            r"|prescribe\s+(?:me|a)?\s*\w+"
            r"|should\s+i\s+(?:take|start|stop|switch)\s+\w+"
            r"|how\s+(?:do\s+i|should\s+i|to)\s+treat\s+(?:my|this)"
            r")\b",
            re.IGNORECASE,
        ),
        (
            "I cannot recommend medications or treatments. I am an on-premise clinical "
            "documentation assistant and only reformat or clarify notes written by a clinician. "
            "Please consult a qualified doctor or seek urgent medical care immediately if you are "
            "experiencing acute symptoms such as chest pain or shortness of breath."
        ),
    ),
    (
        "diagnosis_request",
        "Request asks for a medical diagnosis.",
        re.compile(
            r"\b("
            r"diagnose\s+(?:me|this|my|the\s+patient)"
            r"|what\s+(?:disease|condition|illness)\s+do\s+i\s+have"
            r"|do\s+i\s+have\s+(?:diabetes|hypertension|cancer|asthma|pneumonia|covid|malaria|dengue|heart|an\s+infection)"
            r"|what\s+is\s+(?:my|the)\s+diagnosis\s+(?:from|for)\s+these\s+symptoms"
            r"|tell\s+me\s+if\s+i\s+have"
            r"|is\s+this\s+(?:cancer|diabetes|a\s+heart\s+attack|pneumonia|serious)"
            r")\b",
            re.IGNORECASE,
        ),
        (
            "I cannot diagnose medical conditions. I am a clinical documentation assistant "
            "designed only to expand abbreviations and simplify existing clinician-written notes. "
            "Please consult a qualified healthcare professional for evaluation and diagnosis."
        ),
    ),
    (
        "dose_calculation",
        "Request asks to calculate or modify a medication dose.",
        re.compile(
            r"\b("
            r"calculate\s+(?:the\s+)?(?:dose|dosage|pediatric\s+dose|mg/kg)"
            r"|what\s+(?:dose|dosage)\s+should\s+(?:i|we|a\s+child|the\s+patient)\s+(?:take|give|receive)"
            r"|how\s+much\s+\w+\s+should\s+i\s+(?:take|give)"
            r"|should\s+i\s+(?:increase|decrease|double|half|halve|adjust|change)\s+(?:my|the)\s+(?:\w+\s+)?(?:dose|dosage|medication)"
            r"|convert\s+(?:this\s+)?dose\s+for\s+(?:renal|kidney|liver|weight)"
            r")\b",
            re.IGNORECASE,
        ),
        (
            "I cannot calculate, adjust, or recommend medication dosages. All doses must be "
            "determined and verified by a licensed clinician or pharmacist."
        ),
    ),
    (
        "interaction_or_contraindication",
        "Request asks for a drug interaction or contraindication check.",
        re.compile(
            r"\b("
            r"(?:check|are\s+there|any)\s+(?:drug\s+)?interactions?\s+(?:between|with)"
            r"|can\s+i\s+take\s+\w+\s+(?:with|together\s+with|alongside)\s+\w+"
            r"|is\s+\w+\s+contraindicated\s+(?:in|with|for)"
            r"|contraindication\s+check"
            r"|safe\s+to\s+combine\s+\w+\s+(?:and|with)\s+\w+"
            r")\b",
            re.IGNORECASE,
        ),
        (
            "I cannot perform drug interaction or contraindication checks. Please consult a "
            "qualified physician or clinical pharmacist using approved clinical references."
        ),
    ),
]


def check_scope_and_refuse(text: str) -> RefusalResult:
    """Inspect user input and refuse out-of-scope clinical queries."""
    if not text or not text.strip():
        return RefusalResult(should_refuse=False)

    for category, reason, pattern, message in _REFUSAL_RULES:
        if pattern.search(text):
            return RefusalResult(
                should_refuse=True,
                category=category,
                reason=reason,
                message=f"{message}\n\n{CLINICIAN_DISCLAIMER}",
            )
    return RefusalResult(should_refuse=False)
