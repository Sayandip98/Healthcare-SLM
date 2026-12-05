"""Shared QLoRA training setup, checkpoint resumption, and telemetry logging."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, TrainingArguments
from trl import SFTConfig, SFTTrainer

from src.models.load_model import count_parameters, estimate_model_size_mb, load_tokenizer
from src.models.quantization import get_bnb_config
from src.utils.config import load_yaml
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_jsonl_records(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read JSONL file into list of dicts."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Training data file not found: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Return latest checkpoint directory inside output_dir if one exists."""
    out = Path(output_dir)
    if not out.exists():
        return None
    ckpts = []
    for p in out.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-")[-1])
                ckpts.append((step, str(p)))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def prepare_qlora_model_and_tokenizer(
    model_config_path: str | Path = "configs/model_config.yaml",
    training_config_path: str | Path = "configs/training_config.yaml",
    local_files_only: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load 4-bit quantized base model and attach trainable QLoRA adapters."""
    m_cfg = load_yaml(model_config_path)
    t_cfg = load_yaml(training_config_path)
    model_id = m_cfg["base_model"]["model_id"]
    offline = local_files_only or os.environ.get("HF_HUB_OFFLINE") == "1"

    tokenizer = load_tokenizer(model_id, local_files_only=offline)
    bnb_config = get_bnb_config(m_cfg.get("quantization"))

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map={"": 0} if torch.cuda.is_available() else {"": "cpu"},
        low_cpu_mem_usage=True,
        local_files_only=offline,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    qlora_cfg = t_cfg["qlora"]
    lora_config = LoraConfig(
        r=int(qlora_cfg.get("r", 8)),
        lora_alpha=int(qlora_cfg.get("lora_alpha", 16)),
        lora_dropout=float(qlora_cfg.get("lora_dropout", 0.05)),
        bias=str(qlora_cfg.get("bias", "none")),
        task_type=str(qlora_cfg.get("task_type", "CAUSAL_LM")),
        target_modules=list(qlora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
    )
    model = get_peft_model(model, lora_config)
    for param in model.parameters():
        if param.requires_grad and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float32)
    params = count_parameters(model)
    logger.info("Prepared QLoRA model: %s | footprint=%.2f MB", params, estimate_model_size_mb(model))

    info = {
        "model_id": model_id,
        "quantization": m_cfg.get("quantization"),
        "qlora": qlora_cfg,
        "model_size_mb": estimate_model_size_mb(model),
        **params,
    }
    return model, tokenizer, info


def build_sft_trainer(
    model: Any,
    tokenizer: Any,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    task_cfg: dict[str, Any],
    callbacks: list[Any] | None = None,
) -> SFTTrainer:
    """Construct TRL SFTTrainer compatible with TRL >= 0.12 / 1.x."""
    max_len = int(task_cfg.get("max_seq_length", 192))
    sft_args = SFTConfig(
        output_dir=str(task_cfg["output_dir"]),
        per_device_train_batch_size=int(task_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(task_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(task_cfg.get("learning_rate", 2e-4)),
        num_train_epochs=float(task_cfg.get("num_train_epochs", 1)),
        max_steps=int(task_cfg.get("max_steps", -1)),
        warmup_steps=int(task_cfg.get("warmup_steps", 10)),
        logging_steps=int(task_cfg.get("logging_steps", 10)),
        eval_strategy="steps",
        eval_steps=int(task_cfg.get("eval_steps", 50)),
        save_strategy="steps",
        save_steps=int(task_cfg.get("save_steps", 50)),
        save_total_limit=2,
        # Trainable LoRA weights are float32 while frozen 4-bit base weights compute in float16;
        # disabling Trainer fp16/bf16 flags avoids GradScaler crashes on Turing GPUs.
        fp16=False,
        bf16=False,
        gradient_checkpointing=bool(task_cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=str(task_cfg.get("optim", "paged_adamw_8bit")),
        seed=int(task_cfg.get("seed", 42)),
        report_to="none",
        completion_only_loss=True,
        max_length=max_len,
        packing=False,
    )

    return SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        callbacks=callbacks or [],
    )
