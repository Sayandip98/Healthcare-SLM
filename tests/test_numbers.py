"""Unit tests for number, unit, and emergency threshold preservation."""

from __future__ import annotations

from src.safety.number_validator import extract_numbers, extract_quantities, validate_numbers


def test_preserves_exact_dose_and_unit():
    src = "Take Metformin 500 mg twice daily and return if fever > 102°F."
    out = "Take Metformin 500 mg twice a day. Return if your fever goes above 102°F."
    res = validate_numbers(src, out)
    assert res.passed is True
    assert res.missing_numbers == []
    assert res.extra_numbers == []
    assert res.unit_mismatches == []


def test_detects_changed_dose():
    src = "Take Metformin 500 mg twice daily."
    out = "Take Metformin 250 mg twice daily."
    res = validate_numbers(src, out)
    assert res.passed is False
    assert "500" in res.missing_numbers
    assert "250" in res.extra_numbers


def test_detects_changed_unit():
    src = "Take Levothyroxine 50 mcg once daily."
    out = "Take Levothyroxine 50 mg once daily."
    res = validate_numbers(src, out)
    assert res.passed is False
    assert len(res.unit_mismatches) == 1


def test_detects_missing_fever_threshold():
    src = "Return immediately if fever goes above 102°F."
    out = "Return immediately if you have a fever."
    res = validate_numbers(src, out)
    assert res.passed is False
    assert "102" in res.missing_numbers


def test_hindi_numeral_and_unit_support():
    src = "Take Metformin 500 mg twice daily for 14 days."
    out = "Metformin 500 mg दिन में दो बार 14 दिन तक लें।"
    res = validate_numbers(src, out, allow_hindi_units=True)
    assert res.passed is True


def test_list_bullets_ignored_in_number_extraction():
    nums = extract_numbers("1. Take 500 mg daily.\n2. Return in 2 weeks.")
    assert nums == ["500", "2"]
    quants = extract_quantities("Take 500 mg and check 102°F.")
    assert ("500", "mg") in quants
    assert ("102", "°f") in quants
