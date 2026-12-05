"""Baseline 3A: Deterministic Rule-Based, Regex, and Context-Keyword Dictionary Baseline (No ML)."""

from __future__ import annotations

import re
from typing import Any


# Unambiguous clinical and Indian discharge shorthand rules
UNAMBIGUOUS_RULES: dict[str, str] = {
    "BD": "Twice Daily",
    "BID": "Twice Daily",
    "TDS": "Three Times Daily",
    "TID": "Three Times Daily",
    "QID": "Four Times Daily",
    "SOS": "If Necessary",
    "PRN": "As Needed",
    "STAT": "Immediately",
    "AC": "Before Meals",
    "IV": "Intravenous",
    "IM": "Intramuscular",
    "SC": "Subcutaneous",
    "c/o": "Complaining Of",
    "h/o": "History Of",
    "k/c/o": "Known Case Of",
    "o/e": "On Examination",
    "r/v": "Review",
    "f/u": "Follow Up",
    "SOB": "Shortness of Breath",
    "DM2": "Type 2 Diabetes Mellitus",
    "T2DM": "Type 2 Diabetes Mellitus",
    "HTN": "Hypertension",
    "IHD": "Ischemic Heart Disease",
    "ACS": "Acute Coronary Syndrome",
    "COPD": "Chronic Obstructive Pulmonary Disease",
    "CKD": "Chronic Kidney Disease",
    "CLD": "Chronic Liver Disease",
    "CVA": "Cerebrovascular Accident",
    "CCF": "Congestive Cardiac Failure",
    "DVT": "Deep Vein Thrombosis",
    "ATT": "Anti-Tubercular Therapy",
    "ORS": "Oral Rehydration Solution",
    "AGE": "Acute Gastroenteritis",
    "LRTI": "Lower Respiratory Tract Infection",
    "URTI": "Upper Respiratory Tract Infection",
    "UTI": "Urinary Tract Infection",
    "GERD": "Gastroesophageal Reflux Disease",
    "BPH": "Benign Prostatic Hyperplasia",
    "LSCS": "Lower Segment Cesarean Section",
    "NBM": "Nil By Mouth",
    "NPO": "Nothing By Mouth",
    "B/L": "Bilateral",
    "S/P": "Status Post",
    "NAD": "No Abnormality Detected",
    "WNL": "Within Normal Limits",
    "RBS": "Random Blood Sugar",
    "FBS": "Fasting Blood Sugar",
    "PPBS": "Postprandial Blood Sugar",
    "HbA1c": "Glycated Hemoglobin",
    "LFT": "Liver Function Test",
    "KFT": "Kidney Function Test",
    "RFT": "Renal Function Test",
    "CBC": "Complete Blood Count",
    "USG": "Ultrasonography",
    "NCCT": "Non-Contrast Computed Tomography",
    "CECT": "Contrast-Enhanced Computed Tomography",
    "ECG": "Electrocardiogram",
    "ECHO": "Echocardiogram",
    "PTCA": "Percutaneous Transluminal Coronary Angioplasty",
    "CABG": "Coronary Artery Bypass Grafting",
    "NSAID": "Non-Steroidal Anti-Inflammatory Drug",
    "PPI": "Proton Pump Inhibitor",
    "OPD": "Outpatient Department",
    "IPD": "Inpatient Department",
    "ICU": "Intensive Care Unit",
    "CRF": "Chronic Renal Failure",
    "MI": "Myocardial Infarction",
    "HR": "Heart Rate",
}

# Context-keyword disambiguation rules for ambiguous abbreviations:
# abbr -> (default_expansion, [(compiled_keyword_regex, expansion), ...])
CONTEXT_RULES: dict[str, tuple[str, list[tuple[re.Pattern[str], str]]]] = {
    "OD": (
        "Once Daily",
        [
            (re.compile(r"\b(eye|ophthalm|vision|cataract|slit\s*lamp|cornea|fundus|intraocular|drops\s+instilled\s+in\s+od)\b", re.I), "Right Eye (Oculus Dexter)"),
            (re.compile(r"\b(overdose|sedative|poisoning|toxicology|naloxone|acetylcysteine|gcs)\b", re.I), "Overdose"),
        ],
    ),
    "HS": (
        "At Bedtime",
        [
            (re.compile(r"\b(s1|s2|murmur|auscultation|cvs|pericardial|rub|jvp)\b", re.I), "Heart Sounds"),
        ],
    ),
    "PT": (
        "Physical Therapy",
        [
            (re.compile(r"\b(inr|coagulation|seconds|warfarin|bleeding|biopsy|control\s+\d)\b", re.I), "Prothrombin Time"),
            (re.compile(r"\b(rehab|knee|quadriceps|stroke|fracture|shoulder|exercise|range-of-motion)\b", re.I), "Physical Therapy"),
        ],
    ),
    "MS": (
        "Mitral Stenosis",
        [
            (re.compile(r"\b(optic\s+neuritis|demyelinating|plaques|mri|neurology|interferon|relapsing)\b", re.I), "Multiple Sclerosis"),
            (re.compile(r"\b(eclampsia|pritchard|seizure|obstetric|knee\s+jerk|loading\s+dose|urine\s+output)\b", re.I), "Magnesium Sulfate"),
            (re.compile(r"\b(rheumatic|valve|cm2|echo|la\s+enlargement|opening\s+snap|wilkins)\b", re.I), "Mitral Stenosis"),
        ],
    ),
    "CT": (
        "Computed Tomography",
        [
            (re.compile(r"\b(intercostal|underwater\s+seal|hemopneumothorax|draining|28f|empyema|space)\b", re.I), "Chest Tube"),
            (re.compile(r"\b(bleeding\s+time|capillary|lee-white|bt\s+\d|snakebite|coagulation)\b", re.I), "Clotting Time"),
            (re.compile(r"\b(brain|head|chest|ncct|hrct|contrast|hemorrhage|consolidation)\b", re.I), "Computed Tomography"),
        ],
    ),
    "BP": (
        "Blood Pressure",
        [
            (re.compile(r"\b(acne|gel|cream|topical|dermatology|2\.5%|5%|face)\b", re.I), "Benzoyl Peroxide"),
            (re.compile(r"\b(mmhg|hypertension|vitals|arm|sitting|rest)\b", re.I), "Blood Pressure"),
        ],
    ),
    "PR": (
        "Pulse Rate",
        [
            (re.compile(r"\b(hemorrhoids|piles|prostate|digital|gloved|o'clock|surgical|bleed)\b", re.I), "Per Rectum"),
            (re.compile(r"\b(/min|vitals|temp|rr|spo2|volume|bp)\b", re.I), "Pulse Rate"),
        ],
    ),
    "PC": (
        "After Meals",
        [
            (re.compile(r"\b(lakh|mm3|hemoglobin|tlc|cbc|hematology)\b", re.I), "Platelet Count"),
            (re.compile(r"\b(pc\s+of|clerking|admission|case\s+sheet|cough|fever|swelling)\b", re.I), "Presenting Complaint"),
            (re.compile(r"\b(gastric|gastritis|irritation|tablet|tab\.|calcium|mg)\b", re.I), "After Meals"),
        ],
    ),
    "RA": (
        "Rheumatoid Arthritis",
        [
            (re.compile(r"\b(spo2|oxygen|cannula|weaned|breathing)\b", re.I), "Room Air"),
            (re.compile(r"\b(rv|tricuspid|echocardiography|echo|cath|mmhg|pasp|annular)\b", re.I), "Right Atrium"),
            (re.compile(r"\b(mcp|anti-ccp|joint|polyarthritis|methotrexate|rf|stiffness)\b", re.I), "Rheumatoid Arthritis"),
        ],
    ),
    "PE": (
        "Pulmonary Embolism",
        [
            (re.compile(r"\b(stony\s+dull|cxr|effusion|tap|ultrasound|breath\s+sounds|base)\b", re.I), "Pleural Effusion"),
            (re.compile(r"\b(ctpa|anticoagulation|lmwh|heparin|hypoxia|bilateral)\b", re.I), "Pulmonary Embolism"),
        ],
    ),
    "TB": (
        "Tuberculosis",
        [
            (re.compile(r"\b(bilirubin|lft|sgot|sgpt|alp|jaundice|mg/dl|direct)\b", re.I), "Total Bilirubin"),
            (re.compile(r"\b(sputum|cbnaat|ntep|afb|rifampicin|pulmonary|spine)\b", re.I), "Tuberculosis"),
        ],
    ),
    "SLE": (
        "Systemic Lupus Erythematosus",
        [
            (re.compile(r"\b(cornea|anterior\s+chamber|keratic|uveitis|fundus|ophthalmology)\b", re.I), "Slit Lamp Examination"),
            (re.compile(r"\b(malar|ana|dsdna|lupus|nephritis|rash|cytopenia)\b", re.I), "Systemic Lupus Erythematosus"),
        ],
    ),
    "PA": (
        "Posteroanterior",
        [
            (re.compile(r"\b(pressure|mmhg|catheterization|wedge|hypertension|doppler|diameter)\b", re.I), "Pulmonary Artery"),
            (re.compile(r"\b(x-ray|radiograph|chest|erect|view|film|cardiomegaly)\b", re.I), "Posteroanterior"),
        ],
    ),
    "ASD": (
        "Atrial Septal Defect",
        [
            (re.compile(r"\b(speech|eye\s+contact|child\s+development|behavioral|repetitive|language)\b", re.I), "Autism Spectrum Disorder"),
            (re.compile(r"\b(ostium|shunt|echo|cardiology|s2|closure)\b", re.I), "Atrial Septal Defect"),
        ],
    ),
    "DM": (
        "Diabetes Mellitus",
        [
            (re.compile(r"\b(murmur|auscultation|apex|bell|s1|sternal|regurgitation)\b", re.I), "Diastolic Murmur"),
            (re.compile(r"\b(neuropathy|microalbuminuria|metformin|endocrine|microvascular)\b", re.I), "Diabetes Mellitus"),
        ],
    ),
    "ANC": (
        "Antenatal Care",
        [
            (re.compile(r"\b(neutropenic|tlc|chemotherapy|cbc|transplant|mm3)\b", re.I), "Absolute Neutrophil Count"),
            (re.compile(r"\b(primigravida|weeks|tetanus|ifa|maternity|fetal|fundal)\b", re.I), "Antenatal Care"),
        ],
    ),
}


def rule_based_expand(sentence: str, abbreviation: str) -> str:
    """Resolve abbreviation using deterministic context-keyword regex rules."""
    abbr = abbreviation.strip()
    if abbr in CONTEXT_RULES:
        default_exp, rules = CONTEXT_RULES[abbr]
        for pattern, expansion in rules:
            if pattern.search(sentence):
                return expansion
        return default_exp

    if abbr in UNAMBIGUOUS_RULES:
        return UNAMBIGUOUS_RULES[abbr]

    # Case-insensitive fallback
    upper = abbr.upper()
    for k, v in UNAMBIGUOUS_RULES.items():
        if k.upper() == upper:
            return v
    return abbr


# Simple deterministic phrase-replacement baseline for Task 2 English simplification
_SIMPLIFY_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bk/c/o\b", re.I), "known history of"),
    (re.compile(r"\bh/o\b", re.I), "history of"),
    (re.compile(r"\bc/o\b", re.I), "symptoms of"),
    (re.compile(r"\br/v\b", re.I), "come back for a checkup"),
    (re.compile(r"\bf/u\b", re.I), "follow up"),
    (re.compile(r"\bS/P\b", re.I), "after"),
    (re.compile(r"\bT\.\s*"), ""),
    (re.compile(r"\bTab\.\s*"), ""),
    (re.compile(r"\bCap\.\s*"), ""),
    (re.compile(r"\bSyp\.\s*"), ""),
    (re.compile(r"\bSOB\b"), "shortness of breath"),
    (re.compile(r"\bDM2\b"), "type 2 diabetes"),
    (re.compile(r"\bHTN\b"), "high blood pressure"),
    (re.compile(r"\bOD\b"), "once daily"),
    (re.compile(r"\bBD\b"), "twice daily"),
    (re.compile(r"\bTDS\b"), "three times daily"),
    (re.compile(r"\bQID\b"), "four times daily"),
    (re.compile(r"\bHS\b"), "at bedtime"),
    (re.compile(r"\bSOS\b"), "if needed"),
    (re.compile(r"\bPRN\b"), "as needed"),
    (re.compile(r"\bAC\b"), "before meals"),
    (re.compile(r"\bPC\b"), "after meals"),
    (re.compile(r"\bOPD\b"), "outpatient clinic"),
    (re.compile(r"\bx\s*(\d+)\s*d\b", re.I), r"for \1 days"),
]


def rule_based_simplify_english(source_instruction: str) -> str:
    """Deterministic regex substitution baseline for English discharge simplification."""
    text = source_instruction.strip()
    for pat, repl in _SIMPLIFY_SUBS:
        text = pat.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def evaluate_rule_based_on_items(items: list[dict[str, Any]]) -> list[str]:
    """Predict expansions for a list of Task 1 items."""
    return [rule_based_expand(item["sentence"], item["abbreviation"]) for item in items]
