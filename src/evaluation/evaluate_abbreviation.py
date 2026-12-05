"""Task 1 Evaluation: Exact-match accuracy, per-abbreviation accuracy, confusion summary, and precision-coverage curve."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.metrics import exact_match, normalize_text, token_f1


def score_abbreviation_predictions(
    items: list[dict[str, Any]],
    predictions: list[str],
    confidences: list[float] | None = None,
) -> dict[str, Any]:
    """Compute exact-match accuracy, token F1, per-abbreviation breakdown, and confusion pairs."""
    if len(items) != len(predictions):
        raise ValueError(f"Mismatch: {len(items)} items vs {len(predictions)} predictions")

    n = len(items)
    strict_hits = 0
    norm_hits = 0
    f1_sum = 0.0
    per_abbr_totals: dict[str, int] = defaultdict(int)
    per_abbr_hits: dict[str, int] = defaultdict(int)
    per_cat_totals: dict[str, int] = defaultdict(int)
    per_cat_hits: dict[str, int] = defaultdict(int)
    confusions: Counter[tuple[str, str, str]] = Counter()
    detailed_rows: list[dict[str, Any]] = []

    for idx, (item, pred) in enumerate(zip(items, predictions)):
        gold = str(item["expected_expansion"])
        abbr = str(item["abbreviation"])
        cat = str(item.get("category", "general"))

        is_strict = exact_match(pred, gold, normalize=False)
        is_norm = exact_match(pred, gold, normalize=True)
        f1 = token_f1(pred, gold)

        strict_hits += int(is_strict)
        norm_hits += int(is_norm)
        f1_sum += f1

        per_abbr_totals[abbr] += 1
        per_abbr_hits[abbr] += int(is_norm)
        per_cat_totals[cat] += 1
        per_cat_hits[cat] += int(is_norm)

        if not is_norm:
            confusions[(abbr, normalize_text(gold), normalize_text(pred))] += 1

        detailed_rows.append(
            {
                "id": item.get("id", f"ITEM-{idx}"),
                "abbreviation": abbr,
                "category": cat,
                "expected": gold,
                "predicted": pred,
                "exact_match": is_norm,
                "token_f1": round(f1, 4),
                "confidence": confidences[idx] if confidences else None,
            }
        )

    per_abbr = {
        abbr: {
            "total": per_abbr_totals[abbr],
            "correct": per_abbr_hits[abbr],
            "accuracy": round(per_abbr_hits[abbr] / per_abbr_totals[abbr], 4),
        }
        for abbr in sorted(per_abbr_totals)
    }
    per_cat = {
        cat: {
            "total": per_cat_totals[cat],
            "correct": per_cat_hits[cat],
            "accuracy": round(per_cat_hits[cat] / per_cat_totals[cat], 4),
        }
        for cat in sorted(per_cat_totals)
    }

    top_confusions = [
        {"abbreviation": a, "expected": g, "predicted": p, "count": c}
        for (a, g, p), c in confusions.most_common(20)
    ]

    result: dict[str, Any] = {
        "num_items": n,
        "exact_match_accuracy": round(norm_hits / max(1, n), 4),
        "strict_exact_match_accuracy": round(strict_hits / max(1, n), 4),
        "mean_token_f1": round(f1_sum / max(1, n), 4),
        "per_category": per_cat,
        "per_abbreviation": per_abbr,
        "top_confusions": top_confusions,
        "predictions": detailed_rows,
    }

    if confidences is not None and len(confidences) == n:
        result["precision_coverage_curve"] = compute_precision_coverage_curve(detailed_rows)

    return result


def compute_precision_coverage_curve(
    detailed_rows: list[dict[str, Any]],
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Compute automated precision vs coverage across confidence deferral thresholds."""
    if thresholds is None:
        thresholds = [0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]

    total = len(detailed_rows)
    curve: list[dict[str, Any]] = []
    for thr in thresholds:
        accepted = [r for r in detailed_rows if (r.get("confidence") or 0.0) >= thr]
        coverage = len(accepted) / max(1, total)
        precision = sum(1 for r in accepted if r["exact_match"]) / len(accepted) if accepted else 1.0
        curve.append(
            {
                "threshold": thr,
                "accepted_count": len(accepted),
                "deferred_to_human": total - len(accepted),
                "coverage": round(coverage, 4),
                "precision": round(precision, 4),
            }
        )
    return curve


def plot_precision_coverage_curve(
    curve: list[dict[str, Any]],
    output_path: str | Path = "reports/figures/precision_coverage_curve.png",
    title: str = "Task 1 Human-in-the-Loop Precision vs. Coverage",
) -> Path:
    """Plot and save precision-versus-coverage curve."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    covs = [p["coverage"] * 100 for p in curve]
    precs = [p["precision"] * 100 for p in curve]
    thrs = [p["threshold"] for p in curve]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.plot(covs, precs, marker="o", linewidth=2.0, color="#1565C0")
    for c, p, t in zip(covs, precs, thrs):
        ax.annotate(f"{t:.2f}", (c, p), textcoords="offset points", xytext=(4, 5), fontsize=8)
    ax.set_xlabel("Automated Coverage (% of inputs not deferred)")
    ax.set_ylabel("Exact-Match Precision (%)")
    ax.set_title(title)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
