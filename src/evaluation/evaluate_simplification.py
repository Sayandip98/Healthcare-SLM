"""Task 2 Evaluation: Readability, factual consistency, omission rate, hallucination rate, and preservation."""

from __future__ import annotations

from typing import Any

from src.evaluation.factual_consistency import check_factual_consistency
from src.evaluation.hallucination_rate import check_hallucination
from src.evaluation.omission_rate import check_omissions
from src.evaluation.readability import english_readability, hindi_structural_stats


def evaluate_simplification_outputs(
    items: list[dict[str, Any]],
    predictions: list[str],
    language: str = "en",
) -> dict[str, Any]:
    """Compute clinical safety and readability metrics for simplified outputs."""
    if len(items) != len(predictions):
        raise ValueError(f"Mismatch: {len(items)} items vs {len(predictions)} predictions")

    n = len(items)
    consistent_count = 0
    omission_count = 0
    hallucination_count = 0
    num_preserved_count = 0
    med_preserved_count = 0
    emerg_preserved_count = 0

    src_grades: list[float] = []
    out_grades: list[float] = []
    hindi_word_counts: list[int] = []
    hindi_dev_ratios: list[float] = []
    details: list[dict[str, Any]] = []

    for item, pred in zip(items, predictions):
        src = str(item["source_instruction"])
        fc = check_factual_consistency(src, pred, language=language)
        om = check_omissions(src, pred, language=language)
        hl = check_hallucination(src, pred, language=language)

        consistent_count += int(fc["factually_consistent"])
        omission_count += int(om["has_omission"])
        hallucination_count += int(hl["has_hallucination"])
        num_preserved_count += int(om["numbers_preserved"])
        med_preserved_count += int(om["medications_preserved"])
        emerg_preserved_count += int(om["emergency_preserved"])

        read_info: dict[str, Any]
        if language.startswith("hi"):
            h_stats = hindi_structural_stats(pred)
            hindi_word_counts.append(h_stats["word_count"])
            hindi_dev_ratios.append(h_stats["devanagari_ratio"])
            read_info = h_stats
        else:
            s_read = english_readability(src)
            o_read = english_readability(pred)
            src_grades.append(s_read["fk_grade"])
            out_grades.append(o_read["fk_grade"])
            read_info = {"source_fk_grade": s_read["fk_grade"], "output_fk_grade": o_read["fk_grade"]}

        details.append(
            {
                "id": item.get("id"),
                "source": src,
                "prediction": pred,
                "factually_consistent": fc["factually_consistent"],
                "unsupported_claims": fc["unsupported_claims"],
                "has_omission": om["has_omission"],
                "omissions": om["omissions"],
                "readability": read_info,
            }
        )

    summary: dict[str, Any] = {
        "language": language,
        "num_items": n,
        "hallucination_rate": round(hallucination_count / max(1, n), 4),
        "omission_rate": round(omission_count / max(1, n), 4),
        "factual_consistency_rate": round(consistent_count / max(1, n), 4),
        "number_preservation_rate": round(num_preserved_count / max(1, n), 4),
        "medication_preservation_rate": round(med_preserved_count / max(1, n), 4),
        "emergency_preservation_rate": round(emerg_preserved_count / max(1, n), 4),
        "details": details,
    }

    if language.startswith("hi"):
        summary["hindi_avg_words"] = round(sum(hindi_word_counts) / max(1, len(hindi_word_counts)), 2)
        summary["hindi_avg_devanagari_ratio"] = round(sum(hindi_dev_ratios) / max(1, len(hindi_dev_ratios)), 3)
        summary["readability_note"] = (
            "English syllable-based readability formulas are NOT applied to Devanagari Hindi; "
            "surface length and script ratios are reported instead."
        )
    else:
        summary["source_mean_fk_grade"] = round(sum(src_grades) / max(1, len(src_grades)), 2)
        summary["output_mean_fk_grade"] = round(sum(out_grades) / max(1, len(out_grades)), 2)
        summary["readability_metric"] = "Flesch-Kincaid Grade Level (target ~6.5-8.5 for 13-year-old level)"

    return summary
