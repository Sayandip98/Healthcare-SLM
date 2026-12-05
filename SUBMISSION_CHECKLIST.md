# Assignment Submission Checklist

## 1. Deliverable Status Overview

| # | Requirement | Status | Evidence / Artifact |
|---:|---|---|---|
| 1 | SLM `<= 1.5B` parameters | **PASS** | `Qwen/Qwen2.5-1.5B-Instruct` (`1.54B` params) in `configs/model_config.yaml` |
| 2 | Contextual clinical abbreviation resolution (Task 1) | **PASS** | `src/models/abbreviation_model.py`, `7/7` adversarial `PT/OD/MS` disambiguation tests |
| 3 | English clinical instruction simplification (Task 2) | **PASS** | `src/models/simplification_model.py`, `evaluation_summary.json` (FK Grade `5.61`) |
| 4 | Hindi clinical instruction simplification (Task 2) | **PARTIALLY COMPLETE** | End-to-end Hindi pipeline & safety flags work, but 1.5B Hindi generation degrades (`100%` omission, caught by safety filter); documented in `REMAINING_ISSUES.md` |
| 5 | MeDAL dataset preparation | **PASS** | `src/data/download_datasets.py`, `src/data/prepare_medal.py`, `data/processed/medal_*.jsonl` |
| 6 | MTSamples dataset preparation | **PASS** | `src/data/prepare_mtsamples.py` (`4,999` raw → `2,563` dups removed → clean splits) |
| 7 | MedMCQA reference data | **PASS** | Downloaded (`2,000` train / `1,000` val) and logged in `data/raw/dataset_provenance.json` |
| 8 | Custom 100-item Indian clinical test set | **PASS** | `data/custom_test_100.json` and `data/test/indian_clinical_100.json` (`100` labelled items with notes & sources) |
| 9 | Supervised fine-tuning (SFT) | **PASS** | `src/training/train_abbreviation.py`, `src/training/train_simplification.py` |
| 10 | LoRA / QLoRA adapters | **PASS** | Saved in `models/qwen2.5-1.5b-abbr-qlora/` and `models/qwen2.5-1.5b-simplify-qlora/` |
| 11 | 8-bit or 4-bit quantization | **PASS** | 4-bit NF4 `bitsandbytes` (`src/models/quantization.py`, `1,070.15 MB`) |
| 12 | `<= 8 GB` GPU memory limit | **PASS** | Measured `1.1075 GB` peak inference VRAM, `1.9436 GB` peak training VRAM (GTX 1650 `4.0 GB`) |
| 13 | CPU tokens-per-second measurement | **PASS** | Measured `0.12 tok/s` on Intel Core i5-12450H (`reports/results/efficiency_benchmark.json`) |
| 14 | Three baselines (Base, 7B-14B, Rule/Retrieval) | **PARTIALLY COMPLETE** | Baselines 1, 3A (Rule/Regex), and 3B (TF-IDF Retrieval) executed; Baseline 2 (`Qwen2.5-7B-Instruct`) implemented in `baselines/large_model_baseline.py` (**NOT RUN** locally due to `4 GB` VRAM / `7.68 GB` RAM) |
| 15 | Data contamination checks | **PASS** | `src/data/contamination_check.py` → `reports/results/contamination_report.json` (`overall_clean=true`) |
| 16 | Evaluation metrics (readability, factual, omission, hallucination) | **PASS** | `src/evaluation/*`, `reports/results/evaluation_summary.json`, precision-coverage curve |
| 17 | Hallucination & omission analysis | **PASS** | Reported headline metrics + failure examples in `reports/technical_report.pdf` |
| 18 | 20–30 adversarial tests | **PASS** | `25` probes in `src/evaluation/error_analysis.py` → `reports/results/adversarial_report.json` |
| 19 | Healthcare safety restrictions & refusal | **PASS** | `src/safety/*`, `10/10` scope refusals, `36/36` pytest tests passing |
| 20 | Offline demo (`demo.py`) & Streamlit UI (`app.py`) | **PASS** | Tested offline (`HF_HUB_OFFLINE=1`); all 5 Streamlit pages pass `AppTest` + `HTTP 200` |
| 21 | Reproducible code repository & scripts | **PASS** | `scripts/*.sh`, `scripts/setup.bat`, `requirements.txt`, `configs/*.yaml` |
| 22 | Comprehensive `README.md` | **PASS** | `README.md` verified with 46 working local links |
| 23 | Technical report `<= 4` pages PDF | **PASS** | `reports/technical_report.pdf` (`3` pages, `412,235` bytes; markdown source `reports/final_report.md`) |
| 24 | One-page model card | **PASS** | `models/model_card.md` (and `reports/model_card.md`) populated with measured metrics |
| 25 | Adapter / weights publication | **PARTIALLY COMPLETE** | Local QLoRA adapters saved under `models/` (gitignored due to binary size); manual Hugging Face Hub upload & GitHub push pending |

---

## 2. Exact Execution Commands

```powershell
# 1. Activate environment
conda activate clinical-slm

# 2. Data preparation & contamination audit (online once)
$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"; $env:HF_HUB_DISABLE_XET="1"
python -m src.data.download_datasets --medal-train 3500 --medal-val 300 --medal-test 300
python -m src.data.prepare_medal
python -m src.data.prepare_mtsamples
python -m src.data.create_indian_dataset
python -m src.data.generate_synthetic_data
python -m src.data.contamination_check

# 3. QLoRA fine-tuning (offline after model weights cached)
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python -m src.training.train_abbreviation --offline
python -m src.training.train_simplification --offline

# 4. Baselines, adversarial probes & efficiency benchmarks
python -m src.evaluation.baseline_comparison --medal-limit 60 --offline

# 5. Automated test suite (36 tests)
pytest tests/ -v

# 6. Offline CLI demo & Streamlit app
python demo.py
streamlit run app.py
```

---

## 3. Missing / Incomplete Requirements Summary
1. **Baseline 2 (`Qwen/Qwen2.5-7B-Instruct`) Evaluation:** Blocked locally on `4.0 GB` VRAM / `7.68 GB` RAM; execute `python -m src.evaluation.baseline_comparison --medal-limit 60 --include-7b` on Colab T4 / Kaggle P100 (`12+ GB`).
2. **Hindi Simplification Quality:** `1.5B` model exhibits high omission (`100%`) and occasional Chinese token leakage on Hindi; caught by `safety_filter.py`.
3. **Manual Hub / GitHub Upload:** Push source files to `https://github.com/Sayandip98/Healthcare-SLM` and upload `models/qwen2.5-1.5b-abbr-qlora` and `models/qwen2.5-1.5b-simplify-qlora` to Hugging Face Hub.
