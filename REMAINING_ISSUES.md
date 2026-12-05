# Remaining Issues & Actionable Resolution Steps

## 1. Baseline 2 (`Qwen/Qwen2.5-7B-Instruct`) Not Executed Locally
- **Why it remains:** The local workstation has an NVIDIA GeForce GTX 1650 (`4.00 GB` VRAM) and `7.68 GB` system RAM (`0.81 GB` available during load). A 4-bit 7B model requires `~4.8 GB` for weights alone plus KV cache and CPU offload overhead, exceeding safe local memory limits (`check_7b_feasibility()` blocks execution to avoid OOM/swap thrashing).
- **How to resolve:** Run `baselines/large_model_baseline.py` on a free Colab T4 (`16 GB` VRAM / `12.7 GB` RAM) or Kaggle P100 notebook:
  ```bash
  python -m src.evaluation.baseline_comparison --medal-limit 60 --include-7b
  ```

## 2. Hindi Simplification Quality Degradation in 1.5B Model
- **Why it remains:** `Qwen2.5-1.5B-Instruct` has limited Devanagari Hindi capacity and tokenization efficiency, and was fine-tuned for only `50` steps on `71` bilingual pairs (`142` examples). Outputs showed high omission rate (`100%` strict), drug-name transliteration drift (`Feosirum Sulphat`), and occasional Chinese token leakage (`高血压`). Every flawed Hindi output was successfully flagged by `src/safety/safety_filter.py` (`safety_passed=False`).
- **How to resolve:** Train on a larger human-verified English–Hindi clinical corpus (e.g., 500–2,000 pairs) on a 16 GB GPU, extend Devanagari/medical tokenizer coverage, or pair the English SLM simplifier with a dedicated offline Indic translation model (e.g., AI4Bharat IndicTrans2).

## 3. English Simplification Frequency & Decimal Drift (`ADV-18..25`, `SIMP-TEST`)
- **Why it remains:** At `1.5B` scale with `50` SFT steps (and slight Task 2 overfitting after step 25: `eval_loss` `1.223` -> `1.566`), the model occasionally altered dosing shorthand (`OD` -> `twice daily`, `QID` -> `twice daily`) or dropped numeric durations (`73.33%` omission rate). The deterministic safety layer catches and blocks these before patient delivery.
- **How to resolve:** Re-train Task 2 with early stopping at `25–30` steps on `300+` diverse MTSamples-derived clinician-verified pairs and enforce constrained/verified regeneration on safety-check failure.

## 4. Hugging Face Hub Upload / Git Commit History
- **Why it remains:** Local adapters exist in `models/qwen2.5-1.5b-abbr-qlora` and `models/qwen2.5-1.5b-simplify-qlora` (`models/` is gitignored), and no Hugging Face write token is configured in this environment.
- **How to resolve:** Log in via `huggingface-cli login` and push both adapter directories to your Hugging Face Hub repo, then add the Hub URLs to `README.md` and `reports/model_card.md`. Also stage and commit the source files in Git before submission.
