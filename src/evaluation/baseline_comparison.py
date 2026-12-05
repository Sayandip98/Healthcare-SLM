"""End-to-end baseline comparison, efficiency benchmarking, and visualization."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from baselines.large_model_baseline import check_7b_feasibility, run_large_baseline_abbr, run_large_baseline_simplify
from baselines.retrieval_based import RetrievalAbbreviationBaseline
from baselines.rule_based import evaluate_rule_based_on_items, rule_based_simplify_english
from src.evaluation.error_analysis import run_adversarial_suite
from src.evaluation.evaluate_abbreviation import plot_precision_coverage_curve, score_abbreviation_predictions
from src.evaluation.evaluate_simplification import evaluate_simplification_outputs
from src.models.abbreviation_model import predict_abbreviation
from src.models.inference import ClinicalAssistantEngine
from src.models.load_model import attach_lora_adapter, load_base_model
from src.models.simplification_model import simplify_instruction
from src.training.train_utils import load_jsonl_records
from src.utils.config import load_yaml
from src.utils.hardware import get_gpu_memory_snapshot, get_hardware_info, reset_peak_gpu_memory
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _load_indian_test(path: str | Path = "data/test/indian_clinical_100.json") -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)["items"]


def benchmark_efficiency(
    model_config_path: str | Path = "configs/model_config.yaml",
    eval_config_path: str | Path = "configs/evaluation_config.yaml",
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Measure real GPU VRAM, model size, GPU tok/s, and CPU tok/s on host hardware."""
    e_cfg = load_yaml(eval_config_path)["efficiency_eval"]
    m_cfg = load_yaml(model_config_path)
    hw = get_hardware_info()

    prompts = [
        "Clinical context: c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD.\nTarget abbreviation: BD\nExpanded medical term:",
        "Clinical context: Coagulation workup: PT 16.4 sec, INR 1.38.\nTarget abbreviation: PT\nExpanded medical term:",
        "Original clinical instructions: Take Metformin 500 mg BD. Return if fever > 102°F.\nRewrite in simple English:",
    ]

    gpu_metrics: dict[str, Any] = {}
    if torch.cuda.is_available():
        reset_peak_gpu_memory()
        model, tok, stats = load_base_model(use_4bit=True, device="cuda", local_files_only=local_files_only)
        abbr_dir = Path(m_cfg["adapters"]["abbreviation_adapter_dir"])
        if abbr_dir.exists():
            model = attach_lora_adapter(model, abbr_dir, adapter_name="abbreviation")

        max_tok = int(e_cfg.get("cpu_max_new_tokens", 32))
        total_gen_tokens = 0
        t0 = time.perf_counter()
        for p in prompts:
            inputs = tok(p, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id)
            total_gen_tokens += int(out.shape[1] - inputs["input_ids"].shape[1])
        dt = max(1e-6, time.perf_counter() - t0)
        snap = get_gpu_memory_snapshot()
        gpu_metrics = {
            "quantized_4bit_model_size_mb": stats["model_size_mb"],
            "total_params": stats["total_params"],
            "allocated_vram_gb": snap["allocated_gb"],
            "peak_vram_gb": snap["peak_allocated_gb"],
            "reserved_vram_gb": snap["reserved_gb"],
            "tokens_generated": total_gen_tokens,
            "elapsed_sec": round(dt, 3),
            "tokens_per_sec": round(total_gen_tokens / dt, 2),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # CPU benchmark on actual host CPU
    cpu_model, cpu_tok, cpu_stats = load_base_model(use_4bit=False, device="cpu", local_files_only=local_files_only)
    cpu_max_tok = min(20, int(e_cfg.get("cpu_max_new_tokens", 20)))
    cpu_tokens = 0
    t0 = time.perf_counter()
    for p in prompts[:2]:
        inputs = cpu_tok(p, return_tensors="pt")
        with torch.no_grad():
            out = cpu_model.generate(**inputs, max_new_tokens=cpu_max_tok, do_sample=False, pad_token_id=cpu_tok.pad_token_id)
        cpu_tokens += int(out.shape[1] - inputs["input_ids"].shape[1])
    cpu_dt = max(1e-6, time.perf_counter() - t0)
    cpu_metrics = {
        "cpu_processor": hw["cpu_processor"],
        "fp32_cpu_model_size_mb": cpu_stats["model_size_mb"],
        "tokens_generated": cpu_tokens,
        "elapsed_sec": round(cpu_dt, 3),
        "tokens_per_sec": round(cpu_tokens / cpu_dt, 2),
    }
    del cpu_model
    gc.collect()

    return {"hardware": hw, "gpu_4bit": gpu_metrics, "cpu_fp32": cpu_metrics}


def _save_task1_plot(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=150)
    x = range(len(df))
    w = 0.35
    ax.bar([i - w / 2 for i in x], df["MeDAL_Exact_Match"] * 100, width=w, label="MeDAL Test Set", color="#1E88E5")
    ax.bar([i + w / 2 for i in x], df["Indian_100_Exact_Match"] * 100, width=w, label="Indian 100 Test Set", color="#0D47A1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["Model"], rotation=15, ha="right")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Task 1: Clinical Abbreviation Resolution Across Baselines")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_task2_plot(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    en_df = df[df["Language"] == "en"]
    if en_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=150)
    x = range(len(en_df))
    w = 0.25
    ax.bar([i - w for i in x], en_df["Hallucination_Rate"] * 100, width=w, label="Hallucination Rate (%) ↓", color="#C62828")
    ax.bar(list(x), en_df["Omission_Rate"] * 100, width=w, label="Omission Rate (%) ↓", color="#EF6C00")
    ax.bar([i + w for i in x], en_df["Factual_Consistency"] * 100, width=w, label="Factual Consistency (%) ↑", color="#2E7D32")
    ax.set_xticks(list(x))
    ax.set_xticklabels(en_df["Model"], rotation=15, ha="right")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Task 2 (English): Safety & Consistency Across Baselines")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_full_evaluation(
    medal_limit: int = 150,
    include_7b: bool = False,
    local_files_only: bool = False,
    skip_efficiency: bool = False,
) -> dict[str, Any]:
    """Run all baselines, fine-tuned models, adversarial suite, and efficiency benchmarks."""
    results_dir = Path("reports/results")
    figures_dir = Path("reports/figures")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    medal_test = load_jsonl_records("data/processed/medal_test.jsonl", limit=medal_limit)
    indian_test = _load_indian_test("data/test/indian_clinical_100.json")
    simplify_test = load_jsonl_records("data/processed/simplify_test.jsonl")

    # Training sets strictly for fitting the Retrieval Baseline (Baseline 3B)
    medal_train = load_jsonl_records("data/processed/medal_train.jsonl")
    indian_train = load_jsonl_records("data/synthetic/indian_abbr_train.jsonl")

    # --- Task 1: Baseline 3A (Rule-based) ---
    logger.info("Evaluating Baseline 3A (Rule-based)...")
    rb_medal = evaluate_rule_based_on_items(medal_test)
    rb_indian = evaluate_rule_based_on_items(indian_test)
    rb_medal_res = score_abbreviation_predictions(medal_test, rb_medal)
    rb_indian_res = score_abbreviation_predictions(indian_test, rb_indian)

    # --- Task 1: Baseline 3B (Retrieval + Fuzzy) ---
    logger.info("Evaluating Baseline 3B (TF-IDF Retrieval + Fuzzy)...")
    retriever = RetrievalAbbreviationBaseline()
    retriever.fit(medal_train + indian_train)
    ret_medal = retriever.predict_batch(medal_test)
    ret_indian = retriever.predict_batch(indian_test)
    ret_medal_res = score_abbreviation_predictions(medal_test, ret_medal)
    ret_indian_res = score_abbreviation_predictions(indian_test, ret_indian)

    # --- Baseline 1: Base Model Zero-Shot (Qwen2.5-1.5B-Instruct 4-bit, NO adapter) ---
    cache_dir = results_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    b1_abbr_cache = cache_dir / "b1_abbr.json"
    b1_simp_cache = cache_dir / "b1_simplify.json"

    base_model = None
    base_tok = None
    if not (b1_abbr_cache.exists() and b1_simp_cache.exists()):
        logger.info("Loading Base Qwen2.5-1.5B-Instruct (Zero-Shot)...")
        base_model, base_tok, _ = load_base_model(use_4bit=True, local_files_only=local_files_only)

    if b1_abbr_cache.exists():
        b1_a = json.loads(b1_abbr_cache.read_text(encoding="utf-8"))
        base_medal_preds, base_medal_confs = b1_a["medal_preds"], b1_a["medal_confs"]
        base_ind_preds, base_ind_confs = b1_a["ind_preds"], b1_a["ind_confs"]
    else:
        base_medal_preds, base_medal_confs = [], []
        for idx, item in enumerate(medal_test, 1):
            p, c = predict_abbreviation(base_model, base_tok, item["sentence"], item["abbreviation"], max_new_tokens=20)
            base_medal_preds.append(p)
            base_medal_confs.append(c)
            if idx % 20 == 0:
                logger.info("Baseline 1 MeDAL progress: %d/%d", idx, len(medal_test))

        base_ind_preds, base_ind_confs = [], []
        for idx, item in enumerate(indian_test, 1):
            p, c = predict_abbreviation(base_model, base_tok, item["sentence"], item["abbreviation"], max_new_tokens=20)
            base_ind_preds.append(p)
            base_ind_confs.append(c)
            if idx % 20 == 0:
                logger.info("Baseline 1 Indian-100 progress: %d/%d", idx, len(indian_test))

        b1_abbr_cache.write_text(
            json.dumps(
                {"medal_preds": base_medal_preds, "medal_confs": base_medal_confs, "ind_preds": base_ind_preds, "ind_confs": base_ind_confs},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    if b1_simp_cache.exists():
        b1_s = json.loads(b1_simp_cache.read_text(encoding="utf-8"))
        base_simp_en, base_simp_hi = b1_s["simp_en"], b1_s["simp_hi"]
    else:
        base_simp_en = []
        for idx, item in enumerate(simplify_test, 1):
            base_simp_en.append(simplify_instruction(base_model, base_tok, item["source_instruction"], "en", max_new_tokens=140)[0])
            if idx % 5 == 0:
                logger.info("Baseline 1 Simplify EN progress: %d/%d", idx, len(simplify_test))

        base_simp_hi = []
        for idx, item in enumerate(simplify_test, 1):
            base_simp_hi.append(simplify_instruction(base_model, base_tok, item["source_instruction"], "hi", max_new_tokens=140)[0])
            if idx % 5 == 0:
                logger.info("Baseline 1 Simplify HI progress: %d/%d", idx, len(simplify_test))

        b1_simp_cache.write_text(json.dumps({"simp_en": base_simp_en, "simp_hi": base_simp_hi}, ensure_ascii=False), encoding="utf-8")

    if base_model is not None:
        del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_medal_res = score_abbreviation_predictions(medal_test, base_medal_preds, base_medal_confs)
    base_indian_res = score_abbreviation_predictions(indian_test, base_ind_preds, base_ind_confs)
    base_simp_en_res = evaluate_simplification_outputs(simplify_test, base_simp_en, language="en")
    base_simp_hi_res = evaluate_simplification_outputs(simplify_test, base_simp_hi, language="hi")

    # --- Fine-Tuned QLoRA SLM ---
    ft_abbr_cache = cache_dir / "ft_abbr.json"
    ft_simp_cache = cache_dir / "ft_simplify.json"
    engine = None
    if not (ft_abbr_cache.exists() and ft_simp_cache.exists()):
        logger.info("Loading Fine-Tuned QLoRA SLM...")
        engine = ClinicalAssistantEngine(local_files_only=local_files_only, load_adapters=True)

    if ft_abbr_cache.exists():
        ft_a = json.loads(ft_abbr_cache.read_text(encoding="utf-8"))
        ft_medal_preds, ft_medal_confs = ft_a["medal_preds"], ft_a["medal_confs"]
        ft_ind_preds, ft_ind_confs = ft_a["ind_preds"], ft_a["ind_confs"]
    else:
        ft_medal_preds, ft_medal_confs = [], []
        for idx, item in enumerate(medal_test, 1):
            out = engine.resolve_abbreviation(item["sentence"], item["abbreviation"])
            ft_medal_preds.append(out.get("expansion", ""))
            ft_medal_confs.append(out.get("confidence", 0.0))
            if idx % 20 == 0:
                logger.info("Fine-Tuned MeDAL progress: %d/%d", idx, len(medal_test))

        ft_ind_preds, ft_ind_confs = [], []
        for idx, item in enumerate(indian_test, 1):
            out = engine.resolve_abbreviation(item["sentence"], item["abbreviation"])
            ft_ind_preds.append(out.get("expansion", ""))
            ft_ind_confs.append(out.get("confidence", 0.0))
            if idx % 20 == 0:
                logger.info("Fine-Tuned Indian-100 progress: %d/%d", idx, len(indian_test))

        ft_abbr_cache.write_text(
            json.dumps(
                {"medal_preds": ft_medal_preds, "medal_confs": ft_medal_confs, "ind_preds": ft_ind_preds, "ind_confs": ft_ind_confs},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    if ft_simp_cache.exists():
        ft_s = json.loads(ft_simp_cache.read_text(encoding="utf-8"))
        ft_simp_en, ft_simp_hi, adv_report = ft_s["simp_en"], ft_s["simp_hi"], ft_s["adv_report"]
    else:
        ft_simp_en = []
        for idx, item in enumerate(simplify_test, 1):
            ft_simp_en.append(engine.simplify(item["source_instruction"], "en").get("output", ""))
            if idx % 5 == 0:
                logger.info("Fine-Tuned Simplify EN progress: %d/%d", idx, len(simplify_test))

        ft_simp_hi = []
        for idx, item in enumerate(simplify_test, 1):
            ft_simp_hi.append(engine.simplify(item["source_instruction"], "hi").get("output", ""))
            if idx % 5 == 0:
                logger.info("Fine-Tuned Simplify HI progress: %d/%d", idx, len(simplify_test))

        adv_report = run_adversarial_suite(engine=engine, output_path=results_dir / "adversarial_report.json")
        ft_simp_cache.write_text(
            json.dumps({"simp_en": ft_simp_en, "simp_hi": ft_simp_hi, "adv_report": adv_report}, ensure_ascii=False),
            encoding="utf-8",
        )

    if engine is not None:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ft_medal_res = score_abbreviation_predictions(medal_test, ft_medal_preds, ft_medal_confs)
    ft_indian_res = score_abbreviation_predictions(indian_test, ft_ind_preds, ft_ind_confs)
    ft_simp_en_res = evaluate_simplification_outputs(simplify_test, ft_simp_en, language="en")
    ft_simp_hi_res = evaluate_simplification_outputs(simplify_test, ft_simp_hi, language="hi")

    if "precision_coverage_curve" in ft_indian_res:
        plot_precision_coverage_curve(
            ft_indian_res["precision_coverage_curve"],
            output_path=figures_dir / "precision_coverage_curve.png",
            title="Indian 100 Test Set: Precision vs. Coverage (Fine-Tuned SLM)",
        )

    # --- Task 2: Rule-based English simplification ---
    rb_simp_en = [rule_based_simplify_english(item["source_instruction"]) for item in simplify_test]
    rb_simp_en_res = evaluate_simplification_outputs(simplify_test, rb_simp_en, language="en")

    # --- Baseline 2: Large 7B Open Instruct Model (if feasible / requested) ---
    feasible_7b, reason_7b = check_7b_feasibility()
    large_7b_status: dict[str, Any] = {"evaluated": False, "reason": reason_7b}
    t1_rows = [
        {"Model": "Baseline 3A: Rule/Regex", "MeDAL_Exact_Match": rb_medal_res["exact_match_accuracy"], "MeDAL_F1": rb_medal_res["mean_token_f1"], "Indian_100_Exact_Match": rb_indian_res["exact_match_accuracy"], "Indian_100_F1": rb_indian_res["mean_token_f1"]},
        {"Model": "Baseline 3B: TF-IDF Retrieval", "MeDAL_Exact_Match": ret_medal_res["exact_match_accuracy"], "MeDAL_F1": ret_medal_res["mean_token_f1"], "Indian_100_Exact_Match": ret_indian_res["exact_match_accuracy"], "Indian_100_F1": ret_indian_res["mean_token_f1"]},
        {"Model": "Baseline 1: Base 1.5B (Zero-Shot)", "MeDAL_Exact_Match": base_medal_res["exact_match_accuracy"], "MeDAL_F1": base_medal_res["mean_token_f1"], "Indian_100_Exact_Match": base_indian_res["exact_match_accuracy"], "Indian_100_F1": base_indian_res["mean_token_f1"]},
        {"Model": "Fine-Tuned QLoRA 1.5B (Ours)", "MeDAL_Exact_Match": ft_medal_res["exact_match_accuracy"], "MeDAL_F1": ft_medal_res["mean_token_f1"], "Indian_100_Exact_Match": ft_indian_res["exact_match_accuracy"], "Indian_100_F1": ft_indian_res["mean_token_f1"]},
    ]
    t2_rows = [
        {"Model": "Baseline 3A: Rule/Regex", "Language": "en", "Hallucination_Rate": rb_simp_en_res["hallucination_rate"], "Omission_Rate": rb_simp_en_res["omission_rate"], "Factual_Consistency": rb_simp_en_res["factual_consistency_rate"], "Number_Preservation": rb_simp_en_res["number_preservation_rate"], "Med_Preservation": rb_simp_en_res["medication_preservation_rate"], "FK_Grade": rb_simp_en_res["output_mean_fk_grade"]},
        {"Model": "Baseline 1: Base 1.5B (Zero-Shot)", "Language": "en", "Hallucination_Rate": base_simp_en_res["hallucination_rate"], "Omission_Rate": base_simp_en_res["omission_rate"], "Factual_Consistency": base_simp_en_res["factual_consistency_rate"], "Number_Preservation": base_simp_en_res["number_preservation_rate"], "Med_Preservation": base_simp_en_res["medication_preservation_rate"], "FK_Grade": base_simp_en_res["output_mean_fk_grade"]},
        {"Model": "Fine-Tuned QLoRA 1.5B (Ours)", "Language": "en", "Hallucination_Rate": ft_simp_en_res["hallucination_rate"], "Omission_Rate": ft_simp_en_res["omission_rate"], "Factual_Consistency": ft_simp_en_res["factual_consistency_rate"], "Number_Preservation": ft_simp_en_res["number_preservation_rate"], "Med_Preservation": ft_simp_en_res["medication_preservation_rate"], "FK_Grade": ft_simp_en_res["output_mean_fk_grade"]},
        {"Model": "Baseline 1: Base 1.5B (Zero-Shot)", "Language": "hi", "Hallucination_Rate": base_simp_hi_res["hallucination_rate"], "Omission_Rate": base_simp_hi_res["omission_rate"], "Factual_Consistency": base_simp_hi_res["factual_consistency_rate"], "Number_Preservation": base_simp_hi_res["number_preservation_rate"], "Med_Preservation": base_simp_hi_res["medication_preservation_rate"], "FK_Grade": None},
        {"Model": "Fine-Tuned QLoRA 1.5B (Ours)", "Language": "hi", "Hallucination_Rate": ft_simp_hi_res["hallucination_rate"], "Omission_Rate": ft_simp_hi_res["omission_rate"], "Factual_Consistency": ft_simp_hi_res["factual_consistency_rate"], "Number_Preservation": ft_simp_hi_res["number_preservation_rate"], "Med_Preservation": ft_simp_hi_res["medication_preservation_rate"], "FK_Grade": None},
    ]

    if include_7b and feasible_7b:
        try:
            l_medal = run_large_baseline_abbr(medal_test, force=True)
            l_ind = run_large_baseline_abbr(indian_test, force=True)
            l_en = run_large_baseline_simplify(simplify_test, "en", force=True)
            l_hi = run_large_baseline_simplify(simplify_test, "hi", force=True)
            l_m_res = score_abbreviation_predictions(medal_test, l_medal)
            l_i_res = score_abbreviation_predictions(indian_test, l_ind)
            l_e_res = evaluate_simplification_outputs(simplify_test, l_en, "en")
            l_h_res = evaluate_simplification_outputs(simplify_test, l_hi, "hi")
            t1_rows.append({"Model": "Baseline 2: Qwen2.5-7B-Instruct", "MeDAL_Exact_Match": l_m_res["exact_match_accuracy"], "MeDAL_F1": l_m_res["mean_token_f1"], "Indian_100_Exact_Match": l_i_res["exact_match_accuracy"], "Indian_100_F1": l_i_res["mean_token_f1"]})
            t2_rows.append({"Model": "Baseline 2: Qwen2.5-7B-Instruct", "Language": "en", "Hallucination_Rate": l_e_res["hallucination_rate"], "Omission_Rate": l_e_res["omission_rate"], "Factual_Consistency": l_e_res["factual_consistency_rate"], "Number_Preservation": l_e_res["number_preservation_rate"], "Med_Preservation": l_e_res["medication_preservation_rate"], "FK_Grade": l_e_res["output_mean_fk_grade"]})
            t2_rows.append({"Model": "Baseline 2: Qwen2.5-7B-Instruct", "Language": "hi", "Hallucination_Rate": l_h_res["hallucination_rate"], "Omission_Rate": l_h_res["omission_rate"], "Factual_Consistency": l_h_res["factual_consistency_rate"], "Number_Preservation": l_h_res["number_preservation_rate"], "Med_Preservation": l_h_res["medication_preservation_rate"], "FK_Grade": None})
            large_7b_status = {"evaluated": True, "reason": "Evaluated Qwen2.5-7B-Instruct successfully."}
        except Exception as exc:
            large_7b_status = {"evaluated": False, "reason": f"7B baseline failed on host hardware: {exc}"}

    t1_df = pd.DataFrame(t1_rows)
    t2_df = pd.DataFrame(t2_rows)
    t1_df.to_csv(results_dir / "task1_comparison.csv", index=False)
    t2_df.to_csv(results_dir / "task2_comparison.csv", index=False)
    _save_task1_plot(t1_df, figures_dir / "task1_baseline_comparison.png")
    _save_task2_plot(t2_df, figures_dir / "task2_safety_comparison.png")

    eff_path = results_dir / "efficiency_benchmark.json"
    if skip_efficiency:
        eff = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.exists() else {}
    else:
        eff = benchmark_efficiency(local_files_only=local_files_only)
        with eff_path.open("w", encoding="utf-8") as f:
            json.dump(eff, f, indent=2)

    full_summary = {
        "task1_table": t1_rows,
        "task2_table": t2_rows,
        "baseline2_7b_status": large_7b_status,
        "fine_tuned_details": {
            "medal_test": {k: v for k, v in ft_medal_res.items() if k != "predictions"},
            "indian_100": {k: v for k, v in ft_indian_res.items() if k != "predictions"},
            "simplify_en": {k: v for k, v in ft_simp_en_res.items() if k != "details"},
            "simplify_hi": {k: v for k, v in ft_simp_hi_res.items() if k != "details"},
        },
        "fine_tuned_error_samples": {
            "indian_failures": [r for r in ft_indian_res["predictions"] if not r["exact_match"]][:15],
            "medal_failures": [r for r in ft_medal_res["predictions"] if not r["exact_match"]][:15],
            "simplify_en_failures": [d for d in ft_simp_en_res["details"] if d["has_omission"] or not d["factually_consistent"]][:10],
            "simplify_hi_failures": [d for d in ft_simp_hi_res["details"] if d["has_omission"] or not d["factually_consistent"]][:10],
        },
        "adversarial_summary": {k: v for k, v in adv_report.items() if k != "results"},
        "efficiency": eff,
    }
    with (results_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)

    logger.info("Full evaluation complete -> %s", results_dir / "evaluation_summary.json")
    return full_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full baseline comparison and efficiency evaluation")
    parser.add_argument("--medal-limit", type=int, default=150)
    parser.add_argument("--include-7b", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-efficiency", action="store_true")
    args = parser.parse_args()
    run_full_evaluation(
        medal_limit=args.medal_limit,
        include_7b=args.include_7b,
        local_files_only=args.offline,
        skip_efficiency=args.skip_efficiency,
    )
