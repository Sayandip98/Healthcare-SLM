"""Custom Hugging Face Trainer callbacks for loss tracking and VRAM telemetry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.utils.hardware import get_gpu_memory_snapshot


class MetricsHistoryCallback(TrainerCallback):
    """Record step-by-step train/eval losses and peak GPU VRAM, and plot loss curves."""

    def __init__(self, history_path: str | Path, plot_path: str | Path | None = None) -> None:
        self.history_path = Path(history_path)
        self.plot_path = Path(plot_path) if plot_path else None
        self.records: list[dict[str, Any]] = []

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        entry = {
            "step": state.global_step,
            "epoch": round(float(state.epoch or 0.0), 4),
            "gpu_mem": get_gpu_memory_snapshot(),
            **{k: float(v) for k, v in logs.items() if isinstance(v, (int, float))},
        }
        self.records.append(entry)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if state.log_history and len(state.log_history) >= len(self.records):
            merged: list[dict[str, Any]] = []
            for item in state.log_history:
                merged.append(
                    {
                        "step": int(item.get("step", 0)),
                        "epoch": round(float(item.get("epoch", 0.0)), 4),
                        **{k: float(v) for k, v in item.items() if k not in ("step", "epoch") and isinstance(v, (int, float))},
                    }
                )
            self.records = merged

        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2)

        if self.plot_path is not None and self.records:
            self._save_loss_plot()

    def _save_loss_plot(self) -> None:
        assert self.plot_path is not None
        self.plot_path.parent.mkdir(parents=True, exist_ok=True)
        train_steps = [r["step"] for r in self.records if "loss" in r]
        train_loss = [r["loss"] for r in self.records if "loss" in r]
        eval_steps = [r["step"] for r in self.records if "eval_loss" in r]
        eval_loss = [r["eval_loss"] for r in self.records if "eval_loss" in r]

        if not train_steps and not eval_steps:
            return

        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        if train_steps:
            ax.plot(train_steps, train_loss, label="Train Loss", marker="o", markersize=3, linewidth=1.6)
        if eval_steps:
            ax.plot(eval_steps, eval_loss, label="Validation Loss", marker="s", markersize=4, linewidth=1.8)
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title(self.plot_path.stem.replace("_", " ").title())
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.plot_path)
        plt.close(fig)
