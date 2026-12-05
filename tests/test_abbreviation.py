"""Tests for Task 1 dataset, baselines, and abbreviation scoring."""

from __future__ import annotations

import json
from pathlib import Path

from baselines.retrieval_based import RetrievalAbbreviationBaseline
from baselines.rule_based import rule_based_expand
from src.evaluation.evaluate_abbreviation import compute_precision_coverage_curve, score_abbreviation_predictions


def test_indian_100_dataset_structure_and_size():
    path = Path("data/test/indian_clinical_100.json")
    assert path.exists(), "data/test/indian_clinical_100.json must exist"
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    assert len(items) == 100
    assert data["metadata"]["contains_real_patient_data"] is False

    abbrs = {item["abbreviation"] for item in items}
    for required in ("OD", "BD", "TDS", "QID", "HS", "SOS", "PRN", "PT", "MS", "CT"):
        assert required in abbrs


def test_rule_based_contextual_disambiguation():
    assert rule_based_expand("Continue daily PT for knee quadriceps rehab.", "PT") == "Physical Therapy"
    assert rule_based_expand("Coagulation lab: PT 16.4 seconds, INR 1.38.", "PT") == "Prothrombin Time"
    assert rule_based_expand("Take T. Amlodipine 5 mg OD after breakfast.", "OD") == "Once Daily"
    assert rule_based_expand("Blurred vision in OD with early nuclear cataract.", "OD") == "Right Eye (Oculus Dexter)"
    assert rule_based_expand("Suspected sedative OD in emergency.", "OD") == "Overdose"


def test_retrieval_baseline_fit_and_predict():
    train = [
        {"abbreviation": "PT", "sentence": "Continue daily PT for knee rehabilitation.", "expected_expansion": "Physical Therapy"},
        {"abbreviation": "PT", "sentence": "Coagulation PT 17 seconds INR 1.5.", "expected_expansion": "Prothrombin Time"},
    ]
    ret = RetrievalAbbreviationBaseline()
    ret.fit(train)
    assert ret.predict("Daily PT for knee exercise", "PT") == "Physical Therapy"
    assert ret.predict("Check PT and INR seconds", "PT") == "Prothrombin Time"


def test_precision_coverage_curve_scoring():
    items = [
        {"id": "1", "abbreviation": "BD", "expected_expansion": "Twice Daily"},
        {"id": "2", "abbreviation": "PT", "expected_expansion": "Physical Therapy"},
    ]
    preds = ["Twice Daily", "Prothrombin Time"]
    confs = [0.95, 0.45]
    res = score_abbreviation_predictions(items, preds, confidences=confs)
    assert res["exact_match_accuracy"] == 0.5
    curve = compute_precision_coverage_curve(res["predictions"], thresholds=[0.0, 0.8])
    assert curve[0]["coverage"] == 1.0 and curve[0]["precision"] == 0.5
    assert curve[1]["coverage"] == 0.5 and curve[1]["precision"] == 1.0
