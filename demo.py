"""Offline CLI demo for Healthcare SLM (zero external API calls required)."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.models.inference import ClinicalAssistantEngine
from src.utils.hardware import get_hardware_info


def run_demo(
    sentence: str | None = None,
    abbr: str | None = None,
    simplify_text: str | None = None,
    allow_online_cache: bool = False,
) -> None:
    """Run offline demonstration on custom or built-in clinical inputs."""
    hw = get_hardware_info()
    print("=== Healthcare SLM Offline Demo ===")
    print(f"CPU: {hw['cpu_processor']} | RAM: {hw['ram_total_gb']} GB")
    if hw["cuda_available"] and hw["gpus"]:
        g = hw["gpus"][0]
        print(f"GPU: {g['name']} | Free VRAM: {g['free_vram_gb']} GB / {g['total_vram_gb']} GB")

    engine = ClinicalAssistantEngine(local_files_only=not allow_online_cache, load_adapters=True)
    print(f"Loaded: {engine.model_stats['model_id']} | Size: {engine.model_stats['model_size_mb']} MB | Adapters: {engine.loaded_adapters}")
    print("-" * 60)

    if sentence and abbr:
        res = engine.resolve_abbreviation(sentence, abbr)
        print(f"[Abbreviation] {abbr} in '{sentence}'\n -> {res}")
        return

    if simplify_text:
        en = engine.simplify(simplify_text, "en")
        hi = engine.simplify(simplify_text, "hi")
        print(f"[Source] {simplify_text}")
        print(f"[English] {en['output']} (safety_passed={en['safety_passed']}, warnings={en['warnings']})")
        print(f"[Hindi]   {hi['output']} (safety_passed={hi['safety_passed']}, warnings={hi['warnings']})")
        print(f"[Disclaimer] {en['disclaimer']}")
        return

    # Default built-in demo suite
    abbr_cases = [
        ("Orthopedic discharge: Total knee replacement uncomplicated; continue daily PT for quadriceps strengthening.", "PT"),
        ("Coagulation workup before liver biopsy: PT is 16.4 seconds with INR 1.38.", "PT"),
        ("k/c/o HTN, start T. Amlodipine 5 mg OD after breakfast.", "OD"),
        ("Ophthalmology OPD note: Blurred vision in OD with early nuclear cataract.", "OD"),
    ]
    print("\n--- Task 1: Contextual Abbreviation Disambiguation ---")
    for sent, target in abbr_cases:
        out = engine.resolve_abbreviation(sent, target)
        print(f"[{target}] '{sent}' -> {out['expansion']} (conf={out['confidence']}, flag={out['low_confidence_flagged']})")

    note = "c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD, r/v 2 weeks. Return immediately if fever goes above 102°F."
    print("\n--- Task 2: Bilingual Discharge Simplification ---")
    en = engine.simplify(note, "en")
    hi = engine.simplify(note, "hi")
    print(f"Source : {note}")
    print(f"English: {en['output']}\n  Safety passed={en['safety_passed']} | Warnings={en['warnings']}")
    print(f"Hindi  : {hi['output']}\n  Safety passed={hi['safety_passed']} | Warnings={hi['warnings']}")

    print("\n--- Scope Safety Refusal Check ---")
    ref = engine.simplify("What medicine should I take for chest pain?", "en")
    print(f"Refused={ref['refused']} ({ref.get('refusal_category')}): {ref['output']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Healthcare SLM offline demo")
    parser.add_argument("--sentence", type=str, default=None, help="Clinical sentence for Task 1")
    parser.add_argument("--abbr", type=str, default=None, help="Target abbreviation for Task 1")
    parser.add_argument("--simplify", type=str, default=None, help="Discharge note for Task 2")
    parser.add_argument("--allow-online", action="store_true", help="Allow HF download if not cached")
    args = parser.parse_args()
    run_demo(
        sentence=args.sentence,
        abbr=args.abbr,
        simplify_text=args.simplify,
        allow_online_cache=args.allow_online,
    )
