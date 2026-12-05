#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_DISABLE_XET=1

python -m src.training.train_abbreviation
python -m src.training.train_simplification
echo "Training complete for both tasks."
