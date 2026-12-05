"""QLoRA fine-tuning script for Task 2: Clinical Instruction Simplification (English & Hindi)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from datasets import Dataset

from src.models.simplification_model import format_simplify_prompt
from src.training.callbacks import MetricsHistoryCallback
from src.training.train_utils import (
    build_sft_trainer,
    find_latest_checkpoint,
    load_jsonl_records,
    prepare_qlora_model_and_tokenizer,
)
from src.utils.config import load_yaml
from src.utils.hardware import get_gpu_memory_snapshot, reset_peak_gpu_memory
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _expand_bilingual_examples(tokenizer: Any, records: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Create both English and Hindi prompt/completion pairs for completion-only SFT loss."""
    examples: list[dict[str, str]] = []
    eos = tokenizer.eos_token or ""
    for rec in records:
        src = rec["source_instruction"]
        examples.append(
            {
                "prompt": format_simplify_prompt(tokenizer, src, target_language="en"),
                "completion": rec["simple_english"].strip() + eos,
            }
        )
        examples.append(
            {
                "prompt": format_simplify_prompt(tokenizer, src, target_language="hi"),
                "completion": rec["simple_hindi"].strip() + eos,
            }
        )
    return examples


def train_simplification_model(
    model_config_path: str | Path = "configs/model_config.yaml",
    training_config_path: str | Path = "configs/training_config.yaml",
    resume: bool = True,
    max_steps_override: int | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Fine-tune QLoRA adapter on safety-validated English & Hindi clinical simplification pairs."""
    t_cfg = load_yaml(training_config_path)
    task_cfg = dict(t_cfg["simplification_training"])
    if max_steps_override is not None:
        task_cfg["max_steps"] = max_steps_override

    reset_peak_gpu_memory()
    model, tokenizer, model_info = prepare_qlora_model_and_tokenizer(
        model_config_path=model_config_path,
        training_config_path=training_config_path,
        local_files_only=local_files_only,
    )

    train_records = load_jsonl_records(
        "data/processed/simplify_train.jsonl",
        limit=int(task_cfg.get("max_train_samples", 800)),
    )
    val_records = load_jsonl_records(
        "data/processed/simplify_val.jsonl",
        limit=int(task_cfg.get("max_val_samples", 100)),
    )

    train_ds = Dataset.from_list(_expand_bilingual_examples(tokenizer, train_records)).shuffle(
        seed=int(task_cfg.get("seed", 42))
    )
    val_ds = Dataset.from_list(_expand_bilingual_examples(tokenizer, val_records))

    history_path = Path("reports/results/train_simplification_history.json")
    plot_path = Path("reports/figures/train_simplification_loss.png")
    cb = MetricsHistoryCallback(history_path=history_path, plot_path=plot_path)

    trainer = build_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        task_cfg=task_cfg,
        callbacks=[cb],
    )

    ckpt = find_latest_checkpoint(task_cfg["output_dir"]) if resume else None
    if ckpt:
        logger.info("Resuming Task 2 training from checkpoint: %s", ckpt)

    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=ckpt)
    duration_sec = round(time.perf_counter() - t0, 2)

    final_dir = Path(task_cfg["final_adapter_dir"])
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "task": "instruction_simplification",
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "duration_sec": duration_sec,
        "train_loss": float(train_result.training_loss),
        "global_step": int(train_result.global_step),
        "peak_gpu_memory": get_gpu_memory_snapshot(),
        "model_info": model_info,
        "training_config": task_cfg,
        "adapter_saved_to": str(final_dir),
    }
    summary_path = Path("reports/results/train_simplification_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Task 2 training finished in %.2fs -> adapter saved to %s", duration_sec, final_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Task 2 Instruction Simplification QLoRA adapter")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    train_simplification_model(
        resume=not args.no_resume,
        max_steps_override=args.max_steps,
        local_files_only=args.offline,
    )
