"""Tests for Task 2 simplification metrics, readability, factual consistency, and omission rate."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.evaluate_simplification import evaluate_simplification_outputs
from src.evaluation.factual_consistency import check_factual_consistency
from src.evaluation.omission_rate import check_omissions
from src.evaluation.readability import english_readability, hindi_structural_stats


def test_english_readability_and_hindi_stats():
    en = english_readability("Take Metformin 500 mg twice daily after food. Return if fever goes above 102°F.")
    assert en["fk_grade"] > 0
    hi = hindi_structural_stats("Metformin 500 mg दिन में दो बार भोजन के बाद लें।")
    assert hi["devanagari_ratio"] > 0.5


def test_factual_consistency_and_omission_detection():
    src = "Take Metformin 500 mg BD. Return immediately if fever goes above 102°F."
    good = "Take Metformin 500 mg twice daily. Return immediately if your fever goes above 102°F."
    hallucinated = "Take Metformin 500 mg twice daily and Aspirin 75 mg once daily. Return immediately if fever goes above 102°F."
    omitted = "Take Metformin 500 mg twice daily."

    assert check_factual_consistency(src, good, "en")["factually_consistent"] is True
    assert check_omissions(src, good, "en")["has_omission"] is False

    fc_bad = check_factual_consistency(src, hallucinated, "en")
    assert fc_bad["factually_consistent"] is False

    om_bad = check_omissions(src, omitted, "en")
    assert om_bad["has_omission"] is True
    assert om_bad["emergency_preserved"] is False


def test_simplify_test_split_exists_and_validates():
    p = Path("data/processed/simplify_test.jsonl")
    assert p.exists()
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 10
    res_en = evaluate_simplification_outputs(rows, [r["simple_english"] for r in rows], language="en")
    res_hi = evaluate_simplification_outputs(rows, [r["simple_hindi"] for r in rows], language="hi")
    assert res_en["hallucination_rate"] == 0.0
    assert res_en["omission_rate"] == 0.0
    assert res_hi["hallucination_rate"] == 0.0
    assert res_hi["omission_rate"] == 0.0
