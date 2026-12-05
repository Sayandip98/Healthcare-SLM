"""Contamination checking across train, validation, and held-out test datasets.

Checks:
1. Exact text overlap
2. Normalized alphanumeric text overlap
3. Document ID / abstract_id overlap (for MeDAL)
4. Near-duplicate word 5-gram Jaccard similarity (>= 0.80)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.clean_data import normalize_for_dedup
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = normalize_for_dedup(text).split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_pair_overlap(
    train_texts: list[str],
    eval_texts: list[str],
    pair_name: str,
    ngram_size: int = 5,
    near_dup_threshold: float = 0.80,
) -> dict[str, Any]:
    """Compare a training text list against an evaluation text list for leakage."""
    train_exact = {t.strip() for t in train_texts if t.strip()}
    train_norm = {normalize_for_dedup(t) for t in train_texts if t.strip()}
    train_ngrams = [_word_ngrams(t, n=ngram_size) for t in train_texts if t.strip()]

    # Build inverted index from 5-gram to train indices for fast near-duplicate lookup
    ngram_index: dict[tuple[str, ...], list[int]] = {}
    for idx, ngs in enumerate(train_ngrams):
        for ng in ngs:
            ngram_index.setdefault(ng, []).append(idx)

    exact_hits = 0
    norm_hits = 0
    near_dup_hits = 0
    flagged_examples: list[dict[str, Any]] = []

    for eval_t in eval_texts:
        eval_s = eval_t.strip()
        if not eval_s:
            continue
        is_exact = eval_s in train_exact
        eval_n = normalize_for_dedup(eval_s)
        is_norm = eval_n in train_norm

        if is_exact:
            exact_hits += 1
        if is_norm:
            norm_hits += 1

        eval_ngs = _word_ngrams(eval_s, n=ngram_size)
        candidate_indices: set[int] = set()
        for ng in eval_ngs:
            for ti in ngram_index.get(ng, []):
                candidate_indices.add(ti)

        best_sim = 0.0
        for ti in candidate_indices:
            sim = _jaccard(eval_ngs, train_ngrams[ti])
            if sim > best_sim:
                best_sim = sim

        is_near = best_sim >= near_dup_threshold
        if is_near:
            near_dup_hits += 1

        if is_exact or is_norm or is_near:
            flagged_examples.append(
                {
                    "eval_text": eval_s[:160],
                    "exact_match": is_exact,
                    "normalized_match": is_norm,
                    "max_5gram_jaccard": round(best_sim, 3),
                }
            )

    return {
        "pair": pair_name,
        "train_count": len(train_texts),
        "eval_count": len(eval_texts),
        "exact_overlap": exact_hits,
        "normalized_overlap": norm_hits,
        "near_duplicate_overlap": near_dup_hits,
        "clean": (exact_hits == 0 and norm_hits == 0 and near_dup_hits == 0),
        "flagged_examples": flagged_examples[:10],
    }


def run_contamination_checks(
    processed_dir: str | Path = "data/processed",
    synthetic_dir: str | Path = "data/synthetic",
    indian_test_path: str | Path = "data/test/indian_clinical_100.json",
    results_dir: str | Path = "reports/results",
) -> dict[str, Any]:
    """Run all train/val/test contamination checks and save JSON + Markdown reports."""
    proc = Path(processed_dir)
    synth = Path(synthetic_dir)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    medal_train = _load_jsonl(proc / "medal_train.jsonl")
    medal_val = _load_jsonl(proc / "medal_val.jsonl")
    medal_test = _load_jsonl(proc / "medal_test.jsonl")
    ind_train = _load_jsonl(synth / "indian_abbr_train.jsonl")

    ind_test_items: list[dict[str, Any]] = []
    if Path(indian_test_path).exists():
        with Path(indian_test_path).open("r", encoding="utf-8") as f:
            ind_test_items = json.load(f).get("items", [])

    simp_train = _load_jsonl(proc / "simplify_train.jsonl")
    simp_val = _load_jsonl(proc / "simplify_val.jsonl")
    simp_test = _load_jsonl(proc / "simplify_test.jsonl")

    # Abstract ID overlap for MeDAL
    train_abs = {r.get("abstract_id") for r in medal_train if "abstract_id" in r}
    val_abs = {r.get("abstract_id") for r in medal_val if "abstract_id" in r}
    test_abs = {r.get("abstract_id") for r in medal_test if "abstract_id" in r}

    checks = [
        check_pair_overlap(
            [r["sentence"] for r in medal_train],
            [r["sentence"] for r in medal_val],
            "MeDAL Train vs MeDAL Val",
        ),
        check_pair_overlap(
            [r["sentence"] for r in medal_train],
            [r["sentence"] for r in medal_test],
            "MeDAL Train vs MeDAL Test",
        ),
        check_pair_overlap(
            [r["sentence"] for r in medal_train] + [r["sentence"] for r in ind_train],
            [r["sentence"] for r in ind_test_items],
            "All Task-1 Train (MeDAL + Indian Synth) vs Indian 100 Test",
        ),
        check_pair_overlap(
            [r["source_instruction"] for r in simp_train],
            [r["source_instruction"] for r in simp_val],
            "Simplification Train vs Val",
        ),
        check_pair_overlap(
            [r["source_instruction"] for r in simp_train],
            [r["source_instruction"] for r in simp_test],
            "Simplification Train vs Test",
        ),
    ]

    abstract_overlap = {
        "medal_train_vs_val_abstract_ids": len(train_abs & val_abs),
        "medal_train_vs_test_abstract_ids": len(train_abs & test_abs),
    }

    overall_clean = all(c["clean"] for c in checks) and all(v == 0 for v in abstract_overlap.values())

    report = {
        "overall_clean": overall_clean,
        "abstract_id_overlap": abstract_overlap,
        "checks": checks,
        "methodology": (
            "Checked exact string equality, lowercased punctuation-stripped normalized equality, "
            "MeDAL PubMed abstract_id disjointness, and 5-gram word Jaccard similarity >= 0.80."
        ),
        "limitations": (
            "1) Short clinical boilerplate phrases (e.g. 'take 500 mg twice daily') share short 3-4 word spans; "
            "we use 5-gram Jaccard >= 0.80 to catch near-duplicate sentences rather than shared medical units. "
            "2) Pretrained base models (Qwen2.5) may have seen PubMed abstracts during pretraining, which cannot "
            "be retroactively audited; therefore we evaluate zero-shot base-model performance as Baseline 1 and "
            "report our newly authored Indian 100-item set separately."
        ),
    }

    json_path = out_dir / "contamination_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_lines = [
        "# Data Contamination Check Report",
        "",
        f"**Overall Clean:** `{overall_clean}`",
        f"- MeDAL `abstract_id` overlap (Train vs Val): `{abstract_overlap['medal_train_vs_val_abstract_ids']}`",
        f"- MeDAL `abstract_id` overlap (Train vs Test): `{abstract_overlap['medal_train_vs_test_abstract_ids']}`",
        "",
        "| Split Pair | Train N | Eval N | Exact | Normalized | Near-Dup (5-gram >=0.80) | Clean |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for c in checks:
        md_lines.append(
            f"| {c['pair']} | {c['train_count']} | {c['eval_count']} | "
            f"{c['exact_overlap']} | {c['normalized_overlap']} | {c['near_duplicate_overlap']} | {c['clean']} |"
        )
    md_lines.extend(["", "## Methodology", report["methodology"], "", "## Limitations", report["limitations"], ""])

    md_path = out_dir / "contamination_report.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    logger.info("Contamination check complete (overall_clean=%s) -> %s", overall_clean, json_path)
    return report


if __name__ == "__main__":
    run_contamination_checks()
