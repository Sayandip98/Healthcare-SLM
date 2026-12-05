# Assignment Submission Checklist

| # | Requirement | Status | Evidence |
|---:|---|---|---|
| 1 | SLM `<= 1.5B` parameters | **PASS** | `Qwen/Qwen2.5-1.5B-Instruct` (`1.54B` params) in `configs/model_config.yaml` |
| 2 | Contextual clinical abbreviation resolution (Task 1) | **PASS** | `src/models/abbreviation_model.py`, `7/7` adversarial `PT/OD/MS` disambiguation tests |
| 3 | English clinical instruction simplification (Task 2) | **PASS** | `src/models/simplification_model.py`, `evaluation_summary.json` (FK Grade `5.61`) |
| 4 | Hindi clinical instruction simplification (Task 2) | **PARTIALLY COMPLETE** | End-to-end Hindi pipeline & safety flags work, but 1.5B Hindi generation degrades (`100%` omission, caught by safety filter); documented in `REMAINING_ISSUES.md` |
| 5 | MeDAL dataset preparation | **PASS** | `src/data/download_datasets.py`, `src/data/prepare_medal.py`, `data/processed/medal_*.jsonl` |
| 6 | MTSamples dataset preparation | **PASS** | `src/data/prepare_mtsamples.py` (`4,999` raw -> `2,563` dups removed -> clean splits) |
| 7 | MedMCQA reference data | **PASS** | Downloaded (`2,000` train / `1,000` val) and logged in `dataset_provenance.json` |
| 8 | Indian 100-item independent test set | **PASS** | `data/test/indian_clinical_100.json` (`100` items verified via `pytest`) |
| 9 | Supervised fine-tuning (SFT) | **PASS** | `src/training/train_abbreviation.py`, `src/training/train_simplification.py` |
| 10 | LoRA / QLoRA adapters | **PASS** | Saved in `models/qwen2.5-1.5b-abbr-qlora` and `models/qwen2.5-1.5b-simplify-qlora` |
| 11 | 8-bit or 4-bit quantization | **PASS** | 4-bit NF4 `bitsandbytes` (`src/models/quantization.py`, `1,070.15 MB`) |
| 12 | `<= 8 GB` GPU memory limit | **PASS** | Measured `1.1075 GB` peak inference VRAM, `1.9436 GB` peak training VRAM (GTX 1650 4 GB) |
| 13 | CPU tokens-per-second measurement | **PASS** | Measured `0.12 tok/s` on Intel Core i5-12450H (`efficiency_benchmark.json`) |
| 14 | Three baselines (Base, 7B-14B, Rule/Retrieval) | **PARTIALLY COMPLETE** | Baselines 1, 3A (Rule/Regex), and 3B (TF-IDF Retrieval) executed & reported; Baseline 2 (`Qwen2.5-7B-Instruct`) implemented in `baselines/large_model_baseline.py` but blocked locally by `4 GB` VRAM / `7.68 GB` RAM |
| 15 | Data contamination checks | **PASS** | `src/data/contamination_check.py` -> `contamination_report.json` (`overall_clean=true`) |
| 16 | Evaluation metrics (readability, factual, omission, hallucination) | **PASS** | `src/evaluation/*`, `reports/results/evaluation_summary.json`, precision-coverage curve |
| 17 | Hallucination & omission analysis | **PASS** | Reported headline metrics + concrete failure examples in `reports/final_report.md` |
| 18 | 20–30 adversarial tests | **PASS** | `25` probes in `src/evaluation/error_analysis.py` -> `adversarial_report.json` |
| 19 | Healthcare safety restrictions & refusal | **PASS** | `src/safety/*`, `10/10` scope refusals, `36/36` pytest tests passing |
| 20 | Offline demo (`demo.py`) & Streamlit UI (`app.py`) | **PASS** | Both tested offline (`HF_HUB_OFFLINE=1`); all 5 Streamlit pages pass `AppTest` + `HTTP 200` |
| 21 | Reproducible code repository & scripts | **PASS** | `scripts/*.sh`, `scripts/setup.bat`, `requirements.txt`, `configs/*.yaml` |
| 22 | Comprehensive `README.md` | **PASS** | `README.md` matches actual code, files, and commands |
| 23 | Report `<= 4` pages | **PASS** | `reports/final_report.md` (~1,250 words / <= 4 pages rendered) |
| 24 | One-page model card | **PASS** | `reports/model_card.md` populated with measured metrics |
| 25 | Adapter / weights deliverable | **PARTIALLY COMPLETE** | Local QLoRA adapters saved under `models/` (gitignored due to binary size); Hugging Face Hub upload link pending user upload |
