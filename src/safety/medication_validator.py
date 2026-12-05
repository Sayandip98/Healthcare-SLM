"""Medication name and dosing frequency preservation validator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# Prefix patterns commonly seen in Indian and international prescriptions
_MED_PREFIX_RE = re.compile(
    r"\b(?:T\.?|Tab\.?|Tablet|Cap\.?|Capsule|Inj\.?|Syp\.?|Syrup|Drops|Oint\.?)\s+"
    r"([A-Z][A-Za-z0-9-]{2,}(?:\s+[A-Z][A-Za-z0-9-]{2,})?)",
)

# Drug name immediately preceding dosage (e.g., "Metformin 500 mg")
_MED_BEFORE_DOSE_RE = re.compile(
    r"\b([A-Za-z][A-Za-z-]{3,})\s+\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|ml|iu|units?)\b",
    re.IGNORECASE,
)

# Common clinical medications for fallback detection + Devanagari transliterations
_KNOWN_MEDICATIONS: dict[str, list[str]] = {
    "metformin": ["मेटफॉर्मिन", "मेटफार्मिन"],
    "atorvastatin": ["एटोरवास्टेटिन", "एटोर्वास्टेटिन"],
    "amlodipine": ["एम्लोडिपाइन", "एमलोडिपिन"],
    "aspirin": ["एस्पिरिन"],
    "clopidogrel": ["क्लोपिडोग्रेल"],
    "paracetamol": ["पैरासिटामोल", "पेरासिटामोल"],
    "acetaminophen": ["एसिटामिनोफेन"],
    "amoxicillin": ["एमोक्सिसिलिन", "अमोक्सिसिलिन"],
    "azithromycin": ["एज़िथ्रोमाइसिन", "एजिथ्रोमाइसिन"],
    "pantoprazole": ["पैंटोप्राज़ोल", "पैंटोप्राजोल"],
    "omeprazole": ["ओमेप्राज़ोल", "ओमेप्राजोल"],
    "insulin": ["इंसुलिन"],
    "telmisartan": ["टेल्मिसर्टन", "टेल्मीसार्टन"],
    "losartan": ["लोसार्टन"],
    "furosemide": ["फ्यूरोसेमाइड"],
    "salbutamol": ["साल्बुटामोल"],
    "budesonide": ["ब्यूडेसोनाइड"],
    "ceftriaxone": ["सेफ्ट्रियाक्सोन"],
    "ciprofloxacin": ["सिप्रोफ्लोक्सासिन"],
    "warfarin": ["वारफारिन"],
    "levothyroxine": ["लेवोथायरोक्सिन"],
    "glimepiride": ["ग्लिमेपिराइड"],
    "rosuvastatin": ["रोसुवास्टेटिन"],
    "ramipril": ["रैमीप्रिल"],
    "bisoprolol": ["बिसोप्रोलोल"],
    "ondansetron": ["ऑन्डेनसेट्रॉन"],
    "doxycycline": ["डॉक्सीसाइक्लिन"],
    "cefixime": ["सेफिक्साइम"],
    "prednisolone": ["प्रेडनिसोलोन"],
    "enalapril": ["एनालाप्रिल"],
}

_STOP_WORDS = {
    "take", "give", "drink", "apply", "instill", "use", "restrict", "limit",
    "tablet", "tablets", "capsule", "capsules", "syrup", "injection", "inhaler",
    "dose", "dosage", "every", "hours", "daily", "for", "with", "after", "before",
    "about", "around", "nearly", "least", "maximum", "minimum", "total",
    "over", "under", "above", "below", "fever", "pain", "blood", "sugar",
    "day", "days", "week", "weeks", "month", "months", "water", "fluid", "fluids",
    "liquid", "liquids", "food", "meal", "meals", "drops", "puffs", "solution",
}

# Indian & clinical dosing shorthands mapped to acceptable English and Hindi expansions
DOSING_SHORTHAND_MAP: dict[str, dict[str, list[str]]] = {
    "OD": {
        "en": ["once daily", "once a day", "one time daily", "one time a day", "1 time a day", "od"],
        "hi": ["दिन में एक बार", "रोज एक बार", "प्रतिदिन एक बार", "एक बार"],
    },
    "BD": {
        "en": ["twice daily", "twice a day", "two times a day", "two times daily", "2 times a day", "bd", "bid"],
        "hi": ["दिन में दो बार", "रोज दो बार", "दो बार"],
    },
    "BID": {
        "en": ["twice daily", "twice a day", "two times a day", "two times daily", "2 times a day", "bid"],
        "hi": ["दिन में दो बार", "रोज दो बार", "दो बार"],
    },
    "TDS": {
        "en": ["three times daily", "three times a day", "thrice daily", "3 times a day", "tds", "tid"],
        "hi": ["दिन में तीन बार", "रोज तीन बार", "तीन बार"],
    },
    "TID": {
        "en": ["three times daily", "three times a day", "thrice daily", "3 times a day", "tid"],
        "hi": ["दिन में तीन बार", "रोज तीन बार", "तीन बार"],
    },
    "QID": {
        "en": ["four times daily", "four times a day", "4 times a day", "qid"],
        "hi": ["दिन में चार बार", "चार बार"],
    },
    "HS": {
        "en": ["at bedtime", "before sleep", "at night", "before bed", "hs"],
        "hi": ["सोते समय", "रात को सोते समय", "सोने से पहले"],
    },
    "SOS": {
        "en": ["as needed", "when needed", "if needed", "if necessary", "when necessary", "in emergency", "sos"],
        "hi": ["जरूरत पड़ने पर", "आवश्यकता पड़ने पर", "आवश्यकतानुसार"],
    },
    "PRN": {
        "en": ["as needed", "when needed", "as required", "if needed", "if necessary", "prn"],
        "hi": ["जरूरत पड़ने पर", "आवश्यकता पड़ने पर", "आवश्यकतानुसार"],
    },
}


@dataclass
class MedicationValidationResult:
    """Validation report for medication and dosing frequency preservation."""

    passed: bool
    source_medications: list[str] = field(default_factory=list)
    missing_medications: list[str] = field(default_factory=list)
    hallucinated_medications: list[str] = field(default_factory=list)
    frequency_mismatches: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def extract_medications(text: str) -> list[str]:
    """Extract likely medication names from clinical text."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        clean = name.strip(".,:;()[]").lower()
        if len(clean) < 3 or clean in _STOP_WORDS:
            return
        if clean not in seen:
            seen.add(clean)
            found.append(clean)

    for m in _MED_PREFIX_RE.findall(text):
        _add(m.split()[0])

    for m in _MED_BEFORE_DOSE_RE.findall(text):
        _add(m)

    lowered = text.lower()
    for med, hi_forms in _KNOWN_MEDICATIONS.items():
        if re.search(rf"\b{re.escape(med)}\b", lowered) or any(hf in text for hf in hi_forms):
            _add(med)

    return found


def _med_present_in_output(med: str, output: str) -> bool:
    out_lower = output.lower()
    if re.search(rf"\b{re.escape(med)}\b", out_lower):
        return True
    for hi_form in _KNOWN_MEDICATIONS.get(med, []):
        if hi_form in output:
            return True
    return False


def extract_dosing_shorthands(text: str) -> list[str]:
    """Find Indian/clinical dosing frequency shorthands in source text (context-aware for OD/HS)."""
    found: list[str] = []
    lowered = text.lower()
    for code in DOSING_SHORTHAND_MAP:
        if not re.search(rf"\b{code}\b", text):
            continue
        if code == "OD" and re.search(r"\b(eye|cataract|ophthalm|vision\s+in\s+od|overdose)\b", lowered):
            continue
        if code == "HS" and re.search(r"\b(heart\s+sounds|s1\s+s2|murmur)\b", lowered):
            continue
        found.append(code)
    return found


def validate_medications(
    source: str,
    output: str,
    language: str = "en",
) -> MedicationValidationResult:
    """Validate that source medications are preserved, none are invented, and dosing frequency matches."""
    src_meds = extract_medications(source)
    out_meds = extract_medications(output)

    missing = [m for m in src_meds if not _med_present_in_output(m, output)]
    hallucinated = [m for m in out_meds if m not in src_meds]

    freq_mismatches: list[str] = []
    src_codes = extract_dosing_shorthands(source)
    out_lower = output.lower()
    lang_key = "hi" if language.startswith("hi") else "en"

    for code in src_codes:
        expected_phrases = DOSING_SHORTHAND_MAP[code][lang_key]
        matched = False
        for phrase in expected_phrases:
            if lang_key == "hi":
                if phrase in output:
                    matched = True
                    break
            else:
                if re.search(rf"\b{re.escape(phrase)}\b", out_lower):
                    matched = True
                    break
        if not matched:
            freq_mismatches.append(f"Expected expansion for '{code}' ({expected_phrases[0]}) not found")

    # Catch explicit frequency escalation/downgrade (e.g., OD source turned into "twice daily" without BD/BID in source)
    if lang_key == "en":
        has_bd = any(c in src_codes for c in ("BD", "BID")) or bool(re.search(r"\b(twice\s+daily|twice\s+a\s+day|two\s+times)\b", source, re.I))
        has_tds = any(c in src_codes for c in ("TDS", "TID")) or bool(re.search(r"\b(three\s+times|thrice)\b", source, re.I))
        has_qid = "QID" in src_codes or bool(re.search(r"\bfour\s+times\b", source, re.I))
        if not has_bd and re.search(r"\b(twice\s+daily|twice\s+a\s+day|two\s+times\s+(?:daily|a\s+day))\b", out_lower):
            freq_mismatches.append("Distorted frequency: output introduces 'twice daily' absent from source")
        if not has_tds and re.search(r"\b(three\s+times\s+(?:daily|a\s+day)|thrice\s+daily)\b", out_lower):
            freq_mismatches.append("Distorted frequency: output introduces 'three times daily' absent from source")
        if not has_qid and re.search(r"\bfour\s+times\s+(?:daily|a\s+day)\b", out_lower):
            freq_mismatches.append("Distorted frequency: output introduces 'four times daily' absent from source")

    issues: list[str] = []
    if missing:
        issues.append(f"Missing medications: {', '.join(missing)}")
    if hallucinated:
        issues.append(f"Hallucinated medications not in source: {', '.join(hallucinated)}")
    if freq_mismatches:
        issues.extend(freq_mismatches)

    return MedicationValidationResult(
        passed=(len(issues) == 0),
        source_medications=src_meds,
        missing_medications=missing,
        hallucinated_medications=hallucinated,
        frequency_mismatches=freq_mismatches,
        issues=issues,
    )
