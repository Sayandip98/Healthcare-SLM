"""Clean, extract context windows, deduplicate, and split MeDAL for Task 1."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.data.clean_data import clean_clinical_text, deduplicate_records
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _extract_context_window(text: str, loc_idx: int, window_words: int = 22) -> tuple[str, str]:
    """Extract target abbreviation and a compact surrounding context window around loc_idx."""
    words = text.split()
    if loc_idx < 0 or loc_idx >= len(words):
        return "", ""
    abbr = words[loc_idx]
    start = max(0, loc_idx - window_words)
    end = min(len(words), loc_idx + window_words + 1)
    snippet = clean_clinical_text(" ".join(words[start:end]))
    return abbr, snippet


def prepare_medal_splits(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    window_words: int = 22,
) -> dict[str, Any]:
    """Process raw MeDAL train/validation/test into leakage-free JSONL files."""
    raw_path = Path(raw_dir)
    out_path = Path(processed_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {}
    seen_abstract_ids: set[int] = set()
    abbr_to_expansions_train: dict[str, set[str]] = defaultdict(set)

    # First process train, then validation, then test so abstract_id overlap is strictly blocked
    split_records: dict[str, list[dict[str, Any]]] = {}

    for split_name in ("train", "validation", "test"):
        in_file = raw_path / f"medal_{split_name}.jsonl"
        raw_rows = _load_jsonl(in_file)
        extracted: list[dict[str, Any]] = []
        skipped_invalid = 0
        skipped_cross_split = 0

        for row in raw_rows:
            abs_id = int(row["abstract_id"])
            if split_name != "train" and abs_id in seen_abstract_ids:
                skipped_cross_split += 1
                continue

            locs = row.get("location") or []
            labels = row.get("label") or []
            text = str(row.get("text") or "")
            if not locs or not labels or not text:
                skipped_invalid += 1
                continue

            abbr, snippet = _extract_context_window(text, int(locs[0]), window_words=window_words)
            expansion = clean_clinical_text(str(labels[0]))
            if not abbr or not snippet or not expansion:
                skipped_invalid += 1
                continue

            if split_name == "train":
                seen_abstract_ids.add(abs_id)
                abbr_to_expansions_train[abbr].add(expansion)

            extracted.append(
                {
                    "id": f"MEDAL-{split_name.upper()}-{abs_id}-{locs[0]}",
                    "abstract_id": abs_id,
                    "abbreviation": abbr,
                    "sentence": snippet,
                    "expected_expansion": expansion,
                    "source": "McGill-NLP/medal",
                }
            )

        if split_name == "validation":
            for rec in extracted:
                seen_abstract_ids.add(rec["abstract_id"])

        deduped, removed_dups = deduplicate_records(extracted, key_fields=("abbreviation", "sentence"))
        split_records[split_name] = deduped
        stats[split_name] = {
            "raw_count": len(raw_rows),
            "skipped_invalid": skipped_invalid,
            "skipped_cross_split_abstract": skipped_cross_split,
            "removed_duplicates": removed_dups,
            "final_count": len(deduped),
        }

    # Attach candidate lists built ONLY from training-set observed expansions (zero test leakage)
    for split_name, records in split_records.items():
        for rec in records:
            cands = sorted(abbr_to_expansions_train.get(rec["abbreviation"], set()))
            if split_name == "train" and rec["expected_expansion"] not in cands:
                cands.append(rec["expected_expansion"])
            rec["known_train_candidates"] = cands[:8]

        target_name = "medal_val.jsonl" if split_name == "validation" else f"medal_{split_name}.jsonl"
        _save_jsonl(records, out_path / target_name)
        logger.info("Prepared %s (%d records)", target_name, len(records))

    stats_path = out_path / "medal_prep_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


if __name__ == "__main__":
    prepare_medal_splits()
