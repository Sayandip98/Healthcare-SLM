#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_DISABLE_XET=1

python -m src.data.download_datasets --medal-train 3500 --medal-val 300 --medal-test 300
python -m src.data.prepare_medal
python -m src.data.prepare_mtsamples
python -m src.data.create_indian_dataset
python -m src.data.generate_synthetic_data
python -m src.data.contamination_check
echo "Data preparation and contamination checks complete."
