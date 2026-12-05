# Final Audit Report — Healthcare SLM

**Project:** Healthcare SLM — On-Premise Clinical Documentation Assistant  
**Audit Date:** 2026-12-04  
**Workspace:** `d:\Assignment`

## 1. Environment & Hardware Information
- **OS:** `Windows-10-10.0.26300-SP0`
- **Python Environment:** `clinical-slm` Conda env (`Python 3.11.18`)
- **CPU:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (12th Gen Intel Core i5-12450H, 8 physical / 12 logical cores)
- **System RAM:** `7.68 GB` total
- **GPU:** `NVIDIA GeForce GTX 1650` (`4.0 GB` VRAM, CUDA `13.0` via `torch 2.11.0+cu130`, Compute Capability `7.5`)
- **Dependency Check (`pip check`):** `No broken requirements found.`

## 2. Files Inspected & Submission Deliverables Verified
Inspected the entire repository: `config.yaml`, `configs/*.yaml`, `requirements.txt`, `.gitignore`, `.env.example`, `app.py`, `demo.py`, `README.md`, `baselines/*.py`, `src/data/*.py`, `src/models/*.py`, `src/training/*.py`, `src/evaluation/*.py`, `src/safety/*.py`, `src/utils/*.py`, `scripts/*`, `notebooks/*.ipynb`, `tests/*.py`, `data/test/indian_clinical_100.json`, `data/custom_test_100.json`, `models/model_card.md`, `reports/technical_report.pdf` (verified `3` pages), `reports/final_report.md`, and `reports/model_card.md`.

## 3. Errors Discovered & Fixed During Audit
1. **Hugging Face XET Download Stall on Windows:** `hf-xet 1.8.0` stalled at 0 bytes on `model.safetensors`; resolved by enforcing `HF_HUB_DISABLE_XET=1` and completing multi-range verified download (`3,087,467,144` bytes).
2. **`transformers 5.25` Offline Kernel Fetch Failure:** `AutoModelForCausalLM.from_pretrained` defaulted to `use_kernels=True`, failing offline when probing `kernels-community/rotary`. Fixed by passing `use_kernels=False` in `src/models/load_model.py`, `src/training/train_utils.py`, and `baselines/large_model_baseline.py`.
3. **GTX 1650 `BFloat16` `GradScaler` Crash:** `Qwen2.5-1.5B-Instruct` config specifies `bfloat16`, causing `_amp_foreach_non_finite_check_and_unscale_cuda` failure on Turing SM 7.5. Fixed by loading with `dtype=torch.float16`, keeping trainable LoRA weights in `float32`, and disabling Trainer `GradScaler` (`fp16=False, bf16=False`).
4. **`trl 1.19` `SFTConfig` Parameter Compatibility:** Removed deprecated `warmup_ratio` in favor of `warmup_steps`, and switched training formatting to prompt/completion pairs with `completion_only_loss=True`.
5. **Number & Unit Regex Edge Cases (`src/safety/number_validator.py`):** Fixed `_STANDALONE_NUM_RE` so compact shorthands (`3d`, `DM2`) and sentence-ending integers (`day 4.`, `2 to 3.`) extract cleanly without splitting decimals (`100.4`), and allowed up to 2 intervening words before unit matching.
6. **Substring Safety Bypass (`src/safety/medication_validator.py`):** Fixed critical safety bug where `"od"` matched inside `"food"` and `"before bed"` matched inside `"before bedtime"` (causing `ADV-18` and `ADV-20` to falsely pass!). Replaced substring matching with word-boundary regexes and added explicit frequency escalation/downgrade detection (`OD` -> `twice daily`), plus context-aware `OD`/`HS` disambiguation.
7. **Evaluation Cache & Efficiency Preservation (`src/evaluation/baseline_comparison.py`):** Added 4-stage prediction caching and preserved `efficiency_benchmark.json` when `--skip-efficiency` is passed.
8. **Streamlit UI & Deprecation Audit (`app.py`, `src/models/load_model.py`):** Replaced deprecated `torch_dtype` with `dtype`, replaced `use_container_width=True` with `width="stretch"`, added contextual rationale output on Page 2, and added adversarial safety probe metrics to Page 4.

## 4. Dataset, Model & Training Verification
- **Datasets:** MeDAL (`3,500` train / `300` val / `300` test), MTSamples (`2,070` train / `115` val / `115` test after `2,563` duplicates removed), MedMCQA (`2,000` train / `1,000` val), Indian-100 (`100` items), Synthetic Task 1 (`158`), Synthetic Task 2 (`71` train / `5` val / `15` test).
- **Contamination Check:** `overall_clean = true` (`0` exact, `0` normalized, `0` 5-gram `>=0.80`, `0` MeDAL `abstract_id` overlaps).
- **Training:** Task 1 (`50` steps, `902.87s`, `eval_loss=0.9883`, peak VRAM `1.9436 GB`) and Task 2 (`50` steps, `2730.93s`, `train_loss=0.4867`, `eval_loss=1.566`, peak VRAM `1.9436 GB`) both completed and saved PEFT adapters (`2,179,072` trainable params each).

## 5. Evaluation, Safety & Application Verification
- **Task 1 (`MeDAL N=60`, `Indian-100 N=100`):** Fine-Tuned `21.67%` MeDAL / `58.0%` Indian-100; Base 1.5B `18.33%` / `49.0%`; TF-IDF `18.33%` / `83.0%`; Rule/Regex `0.0%` / `100.0%`.
- **Task 2 (`N=15`):** English Fine-Tuned `20.0%` hallucination, `73.33%` omission, `66.67%` number preservation, `100.0%` emergency preservation, `5.61` FK Grade. Hindi Fine-Tuned `20.0%` hallucination, `100.0%` omission (caught by safety validators).
- **Adversarial Probes (`25` cases):** `10/10` scope refusals passed; `10/15` documentation probes passed (`7/7` ambiguous disambiguation probes passed; unsafe frequency/number outputs flagged).
- **Efficiency:** `1,070.15 MB` 4-bit footprint, `1.1075 GB` peak inference VRAM, `3.0 tok/s` GPU, `0.12 tok/s` CPU FP32.
- **Automated Tests (`pytest tests/ -v`):** `36 passed` in `51.11s` (including `test_offline_real_model_inference`).
- **Offline Demo & Streamlit UI:** `demo.py` executed end-to-end offline (`HF_HUB_OFFLINE=1`). All 5 Streamlit pages passed `AppTest` with zero exceptions, and headless server returned `HTTP 200: ok` on `/_stcore/health`.
