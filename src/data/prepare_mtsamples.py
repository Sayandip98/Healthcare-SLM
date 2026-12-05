"""Clean, extract discharge/instruction segments, deduplicate, and split MTSamples."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.data.clean_data import clean_clinical_text, deduplicate_records
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SECTION_SPLIT_RE = re.compile(
    r"(DISCHARGE INSTRUCTIONS?|INSTRUCTIONS?|FOLLOW[- ]?UP|MEDICATIONS?(?:\s+ON\s+DISCHARGE)?|"
    r"DISCHARGE MEDICATIONS?|PLAN|ASSESSMENT AND PLAN|RECOMMENDATIONS?)\s*[:,]",
    re.IGNORECASE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def extract_instruction_excerpt(transcription: str, max_words: int = 85) -> str:
    """Extract a concise, patient-relevant clinical instruction or plan excerpt from MTSamples."""
    text = clean_clinical_text(transcription)
    if not text:
        return ""

    match = _SECTION_SPLIT_RE.search(text)
    if match:
        tail = text[match.start():]
        words = tail.split()[:max_words]
        return " ".join(words)

    # Fallback: take description/first clinical paragraph up to max_words
    words = text.split()[:max_words]
    return " ".join(words)


def prepare_mtsamples(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
) -> dict[str, Any]:
    """Clean and split MTSamples into train/val/test JSONL files."""
    raw_file = Path(raw_dir) / "mtsamples.jsonl"
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _load_jsonl(raw_file)
    preferred_specialties = {
        "Discharge Summary",
        "Consult - History and Phy.",
        "General Medicine",
        "Cardiovascular / Pulmonary",
        "Emergency Room Reports",
        "Endocrinology",
        "Gastroenterology",
        "Nephrology",
        "Pediatrics - Neonatal",
        "Surgery",
    }

    extracted: list[dict[str, Any]] = []
    for row in raw_rows:
        specialty = str(row.get("medical_specialty") or "").strip()
        transcription = str(row.get("transcription") or "").strip()
        if not transcription:
            continue
        excerpt = extract_instruction_excerpt(transcription)
        if len(excerpt.split()) < 15:
            continue
        extracted.append(
            {
                "id": f"MTS-{row['row_id']}",
                "medical_specialty": specialty,
                "sample_name": str(row.get("sample_name") or "").strip(),
                "description": clean_clinical_text(str(row.get("description") or "")),
                "instruction_excerpt": excerpt,
                "is_discharge_or_plan": specialty in preferred_specialties,
                "source": "harishnair04/mtsamples",
            }
        )

    deduped, removed_dups = deduplicate_records(extracted, key_fields=("instruction_excerpt",))
    # Prioritize discharge summaries and plan excerpts
    deduped.sort(key=lambda r: (not r["is_discharge_or_plan"], r["id"]))

    n = len(deduped)
    n_test = min(150, max(50, int(n * 0.05)))
    n_val = min(150, max(50, int(n * 0.05)))
    test_rows = deduped[:n_test]
    val_rows = deduped[n_test : n_test + n_val]
    train_rows = deduped[n_test + n_val :]

    _save_jsonl(train_rows, out_dir / "mtsamples_train.jsonl")
    _save_jsonl(val_rows, out_dir / "mtsamples_val.jsonl")
    _save_jsonl(test_rows, out_dir / "mtsamples_test.jsonl")

    stats = {
        "raw_count": len(raw_rows),
        "after_filter": len(extracted),
        "removed_duplicates": removed_dups,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_count": len(test_rows),
    }
    with (out_dir / "mtsamples_prep_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("Prepared MTSamples splits: %s", stats)
    return stats


if __name__ == "__main__":
    prepare_mtsamples()
