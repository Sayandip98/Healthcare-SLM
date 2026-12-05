"""Baseline 2: Zero-Shot 7B-14B Open-Weight Instruction Model Evaluation.

Designed for comparison only (never a runtime dependency of the offline hospital app).
Supports 4-bit quantized loading with automatic CPU/disk offload on memory-constrained hardware,
and reports cleanly if host RAM/VRAM is insufficient to evaluate a 7B model locally.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.models.abbreviation_model import predict_abbreviation
from src.models.simplification_model import simplify_instruction
from src.utils.logger import get_logger

logger = get_logger(__name__)


def check_7b_feasibility(min_total_ram_gb: float = 12.0, min_vram_gb: float = 6.0) -> tuple[bool, str]:
    """Check whether local hardware can realistically host a 7B 4-bit model without swapping/OOM."""
    vm = psutil.virtual_memory()
    total_ram_gb = vm.total / (1024**3)
    vram_gb = 0.0
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    if vram_gb >= min_vram_gb:
        return True, f"GPU VRAM {vram_gb:.2f} GB sufficient for 4-bit 7B model."
    if total_ram_gb >= min_total_ram_gb:
        return True, f"CPU RAM {total_ram_gb:.2f} GB sufficient for 7B offload."
    return (
        False,
        f"Local machine has {vram_gb:.2f} GB VRAM and {total_ram_gb:.2f} GB system RAM. "
        f"Qwen2.5-7B-Instruct (4-bit ~4.8 GB weights + KV cache) exceeds 4 GB VRAM and risks OOM "
        f"under 8 GB system RAM. Run with --force on Colab/Kaggle (>=12 GB GPU/RAM) to evaluate Baseline 2.",
    )


def load_large_baseline_model(
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    force: bool = False,
) -> tuple[Any, AutoTokenizer]:
    """Load 7B-14B zero-shot instruct baseline model."""
    feasible, reason = check_7b_feasibility()
    if not feasible and not force:
        raise MemoryError(reason)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    offload_dir = Path("offload/qwen7b")
    offload_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading 7B baseline model %s...", model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        offload_folder=str(offload_dir),
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.eval()
    return model, tokenizer


def run_large_baseline_abbr(
    items: list[dict[str, Any]],
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    force: bool = False,
) -> list[str]:
    """Run zero-shot abbreviation resolution with the 7B baseline model."""
    model, tok = load_large_baseline_model(model_id=model_id, force=force)
    preds: list[str] = []
    for item in items:
        pred, _ = predict_abbreviation(model, tok, item["sentence"], item["abbreviation"])
        preds.append(pred)
    return preds


def run_large_baseline_simplify(
    items: list[dict[str, Any]],
    language: str = "en",
    model_id: str = "Qwen/Qwen2.5-7B-Instruct",
    force: bool = False,
) -> list[str]:
    """Run zero-shot simplification with the 7B baseline model."""
    model, tok = load_large_baseline_model(model_id=model_id, force=force)
    preds: list[str] = []
    for item in items:
        pred, _ = simplify_instruction(model, tok, item["source_instruction"], target_language=language)
        preds.append(pred)
    return preds
