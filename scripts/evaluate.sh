#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_DISABLE_XET=1

python -m src.evaluation.baseline_comparison --medal-limit 150 --offline
pytest tests/ -v
echo "Evaluation and tests complete."
