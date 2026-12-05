"""Download public datasets (MeDAL, MTSamples, MedMCQA) and record provenance metadata."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import load_dataset

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download_medal(
    output_dir: Path,
    train_limit: int = 5000,
    val_limit: int = 500,
    test_limit: int = 500,
) -> dict[str, Any]:
    """Stream and save a clean subset of McGill-NLP/medal (parquet revision)."""
    logger.info("Downloading MeDAL splits (train=%d, val=%d, test=%d)...", train_limit, val_limit, test_limit)
    limits = {"train": train_limit, "validation": val_limit, "test": test_limit}
    counts: dict[str, int] = {}

    for split_name, limit in limits.items():
        ds = load_dataset(
            "McGill-NLP/medal",
            revision="refs/convert/parquet",
            split=split_name,
            streaming=True,
        )
        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break
            rows.append(
                {
                    "abstract_id": int(row["abstract_id"]),
                    "text": str(row["text"]),
                    "location": [int(x) for x in row["location"]],
                    "label": [str(x) for x in row["label"]],
                }
            )
        out_path = output_dir / f"medal_{split_name}.jsonl"
        _save_jsonl(rows, out_path)
        counts[split_name] = len(rows)
        logger.info("Saved %d MeDAL %s rows to %s", len(rows), split_name, out_path)

    return {
        "name": "MeDAL (Medical Abbreviation Disambiguation Dataset for Natural Language Understanding)",
        "hf_id": "McGill-NLP/medal",
        "revision": "refs/convert/parquet",
        "url": "https://huggingface.co/datasets/McGill-NLP/medal",
        "alternate_url": "https://zenodo.org/records/4482922",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "licence": "NLM PubMed Abstracts Terms / MIT code license (McGill-NLP/medal)",
        "row_counts": counts,
    }


def download_mtsamples(output_dir: Path) -> dict[str, Any]:
    """Download publicly available de-identified MTSamples dataset."""
    logger.info("Downloading MTSamples (harishnair04/mtsamples)...")
    ds = load_dataset("harishnair04/mtsamples", split="train")
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        rows.append(
            {
                "row_id": idx,
                "description": str(row.get("description") or ""),
                "medical_specialty": str(row.get("medical_specialty") or "").strip(),
                "sample_name": str(row.get("sample_name") or "").strip(),
                "transcription": str(row.get("transcription") or ""),
                "keywords": str(row.get("keywords") or ""),
            }
        )
    out_path = output_dir / "mtsamples.jsonl"
    _save_jsonl(rows, out_path)
    logger.info("Saved %d MTSamples rows to %s", len(rows), out_path)

    return {
        "name": "MTSamples (De-identified Medical Transcription Samples)",
        "hf_id": "harishnair04/mtsamples",
        "url": "https://huggingface.co/datasets/harishnair04/mtsamples",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "licence": "Apache-2.0 (public de-identified medical transcription samples)",
        "row_counts": {"train": len(rows)},
    }


def download_medmcqa(
    output_dir: Path,
    train_limit: int = 2000,
    val_limit: int = 1000,
) -> dict[str, Any]:
    """Download MedMCQA subset for Indian medical terminology analysis."""
    logger.info("Downloading MedMCQA (openlifescienceai/medmcqa)...")
    counts: dict[str, int] = {}
    for split_name, limit in [("train", train_limit), ("validation", val_limit)]:
        ds = load_dataset("openlifescienceai/medmcqa", split=split_name, streaming=True)
        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break
            rows.append(
                {
                    "id": str(row.get("id") or ""),
                    "question": str(row.get("question") or ""),
                    "subject_name": str(row.get("subject_name") or ""),
                    "topic_name": str(row.get("topic_name") or ""),
                    "exp": str(row.get("exp") or ""),
                }
            )
        out_path = output_dir / f"medmcqa_{split_name}.jsonl"
        _save_jsonl(rows, out_path)
        counts[split_name] = len(rows)
        logger.info("Saved %d MedMCQA %s rows to %s", len(rows), split_name, out_path)

    return {
        "name": "MedMCQA (AIIMS / NEET-PG Medical Entrance Dataset)",
        "hf_id": "openlifescienceai/medmcqa",
        "url": "https://huggingface.co/datasets/openlifescienceai/medmcqa",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "licence": "Apache-2.0",
        "row_counts": counts,
    }


def download_all(
    raw_dir: str | Path = "data/raw",
    medal_train: int = 5000,
    medal_val: int = 500,
    medal_test: int = 500,
) -> Path:
    """Download all public datasets and persist provenance manifest."""
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "contains_real_patient_data": False,
        "datasets": [
            download_medal(out_dir, train_limit=medal_train, val_limit=medal_val, test_limit=medal_test),
            download_mtsamples(out_dir),
            download_medmcqa(out_dir),
        ],
    }

    manifest_path = out_dir / "dataset_provenance.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)
    logger.info("Saved dataset provenance manifest to %s", manifest_path)
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download public datasets for Healthcare SLM")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--medal-train", type=int, default=5000)
    parser.add_argument("--medal-val", type=int, default=500)
    parser.add_argument("--medal-test", type=int, default=500)
    args = parser.parse_args()
    download_all(args.raw_dir, args.medal_train, args.medal_val, args.medal_test)
