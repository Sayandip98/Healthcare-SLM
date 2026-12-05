"""QLoRA fine-tuning script for Task 1: Clinical Abbreviation Resolution."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from datasets import Dataset

from src.models.abbreviation_model import format_abbr_prompt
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


def train_abbreviation_model(
    model_config_path: str | Path = "configs/model_config.yaml",
    training_config_path: str | Path = "configs/training_config.yaml",
    resume: bool = True,
    max_steps_override: int | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Fine-tune QLoRA adapter on MeDAL + synthetic Indian clinical abbreviation training data."""
    t_cfg = load_yaml(training_config_path)
    task_cfg = dict(t_cfg["abbreviation_training"])
    if max_steps_override is not None:
        task_cfg["max_steps"] = max_steps_override

    reset_peak_gpu_memory()
    model, tokenizer, model_info = prepare_qlora_model_and_tokenizer(
        model_config_path=model_config_path,
        training_config_path=training_config_path,
        local_files_only=local_files_only,
    )

    medal_train = load_jsonl_records(
        "data/processed/medal_train.jsonl",
        limit=int(task_cfg.get("max_train_samples", 3000)),
    )
    indian_train = load_jsonl_records("data/synthetic/indian_abbr_train.jsonl")
    medal_val = load_jsonl_records(
        "data/processed/medal_val.jsonl",
        limit=int(task_cfg.get("max_val_samples", 300)),
    )

    # Oversample Indian clinical shorthand 3x so dosing shorthands & Indian contexts are well learned
    combined_train = medal_train + indian_train * 3
    eos = tokenizer.eos_token or ""
    train_texts = [
        {
            "prompt": format_abbr_prompt(tokenizer, rec["sentence"], rec["abbreviation"]),
            "completion": rec["expected_expansion"].strip() + eos,
        }
        for rec in combined_train
    ]
    val_texts = [
        {
            "prompt": format_abbr_prompt(tokenizer, rec["sentence"], rec["abbreviation"]),
            "completion": rec["expected_expansion"].strip() + eos,
        }
        for rec in medal_val
    ]

    train_ds = Dataset.from_list(train_texts).shuffle(seed=int(task_cfg.get("seed", 42)))
    val_ds = Dataset.from_list(val_texts)

    history_path = Path("reports/results/train_abbreviation_history.json")
    plot_path = Path("reports/figures/train_abbreviation_loss.png")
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
        logger.info("Resuming Task 1 training from checkpoint: %s", ckpt)

    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=ckpt)
    duration_sec = round(time.perf_counter() - t0, 2)

    final_dir = Path(task_cfg["final_adapter_dir"])
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    summary = {
        "task": "abbreviation_resolution",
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
    summary_path = Path("reports/results/train_abbreviation_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Task 1 training finished in %.2fs -> adapter saved to %s", duration_sec, final_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Task 1 Abbreviation Resolution QLoRA adapter")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    train_abbreviation_model(
        resume=not args.no_resume,
        max_steps_override=args.max_steps,
        local_files_only=args.offline,
    )
