# Healthcare SLM — On-Premise Clinical Documentation Assistant

An offline, privacy-preserving Small Language Model (SLM) system (`Qwen2.5-1.5B-Instruct`, 4-bit NF4 QLoRA) designed to run entirely inside hospital infrastructure (`<= 8 GB` GPU VRAM, zero external API calls) for two clinical documentation workflows:

1. **Task 1 — Contextual Clinical Abbreviation Resolution:** Disambiguates medical and Indian prescription shorthand (`PT`, `OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `MS`, `CT`, etc.) using surrounding clinical context.
2. **Task 2 — Bilingual Discharge Instruction Simplification:** Rewrites clinician discharge instructions into plain English (~13-year-old reading level) and Hindi (Devanagari) while strictly preserving every medication name, dose, unit, frequency, and emergency warning.

> **Regulatory Scope Boundary:** This software is a **clinical documentation assistant only**. It is **not** a clinical decision-support system or diagnostic medical device. It never diagnoses diseases, recommends treatments, calculates doses, or checks drug interactions/contraindications. Every output requires qualified clinician review before reaching a patient.

---

## Architecture & Project Structure

```text
├── app.py                          # Offline 5-page Streamlit hospital UI
├── demo.py                         # Offline CLI demonstration script
├── config.yaml                     # Root paths and sub-config references
├── configs/                        # Model, training, and evaluation YAML configs
├── baselines/                      # Baselines 2 (7B) and 3 (Rule/Regex & TF-IDF Retrieval)
├── data/
│   ├── raw/                        # Downloaded public datasets + dataset_provenance.json
│   ├── processed/                  # Cleaned/deduplicated MeDAL, MTSamples, and simplification splits
│   ├── synthetic/                  # Disjoint synthetic Indian shorthand training data
│   └── test/indian_clinical_100.json # 100-item held-out Indian clinical test set
├── notebooks/                      # Exploration, ambiguity, training, and evaluation notebooks
├── reports/
│   ├── final_report.md             # <= 4-page technical report
│   ├── model_card.md               # 1-page model card
│   ├── results/                    # JSON/CSV metrics, contamination & adversarial reports
│   └── figures/                    # Loss curves, baseline charts, precision-coverage curve
├── scripts/                        # Reproducible setup, data prep, train, and eval scripts
├── src/
│   ├── data/                       # Download, cleaning, MeDAL/MTSamples prep, contamination checks
│   ├── models/                     # 4-bit loading, prompt formatting, confidence scoring, engine
│   ├── training/                   # QLoRA SFT trainers and loss/VRAM callbacks
│   ├── evaluation/                 # Exact match, readability, hallucination/omission, baselines
│   ├── safety/                     # Scope refusal, number/unit/med/emergency validators
│   └── utils/                      # Logging, hardware telemetry, shared normalization
└── tests/                          # Pytest suite (safety, numbers, tasks, offline inference)
```

---

## Technology Stack

- **Python:** 3.11
- **Model & Quantization:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B params, Apache-2.0) + `bitsandbytes` 4-bit NF4 (`float16` compute, double quantization)
- **Fine-Tuning:** `peft` (QLoRA rank-8 adapters on `q_proj, k_proj, v_proj, o_proj`), `trl` (`SFTTrainer`), `paged_adamw_8bit`, gradient checkpointing
- **NLP & Evaluation:** `datasets`, `evaluate`, `scikit-learn`, `rapidfuzz`, `textstat`, `nltk`, `matplotlib`, `seaborn`
- **UI & Testing:** `streamlit`, `pytest`

---

## Dataset Sources & Licences

Zero real patient data is used anywhere in this repository. All downloaded sources and licences are logged in `data/raw/dataset_provenance.json`:

| Dataset | Source | Licence / Terms | Purpose |
|---|---|---|---|
| **MeDAL** | `McGill-NLP/medal` (`refs/convert/parquet`) | NLM PubMed Abstracts Terms / MIT | Biomedical abbreviation disambiguation (Task 1) |
| **MTSamples** | `harishnair04/mtsamples` | Apache-2.0 | De-identified transcription & discharge instruction patterns (Task 2) |
| **MedMCQA** | `openlifescienceai/medmcqa` | Apache-2.0 | Indian medical terminology analysis (non-diagnostic) |
| **Indian Clinical 100** | `data/test/indian_clinical_100.json` | Authored from MoHFW STG / ICMR / WHO / RxNorm | Held-out Indian shorthand & ambiguity test set |

---

## Installation

### Windows (PowerShell)
```powershell
conda create -n clinical-slm python=3.11 -y
conda activate clinical-slm
# Install PyTorch matching your CUDA driver first (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
```

### Linux / macOS
```bash
bash scripts/setup.sh
```

---

## Reproducible Pipeline

### 1. Data Preparation & Contamination Check
```bash
# Linux
bash scripts/prepare_data.sh
```
```powershell
# Windows PowerShell
$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"; $env:HF_HUB_DISABLE_XET="1"
python -m src.data.download_datasets --medal-train 3500 --medal-val 300 --medal-test 300
python -m src.data.prepare_medal
python -m src.data.prepare_mtsamples
python -m src.data.create_indian_dataset
python -m src.data.generate_synthetic_data
python -m src.data.contamination_check
```

### 2. QLoRA Fine-Tuning (Task 1 & Task 2 Independently)
```powershell
python -m src.training.train_abbreviation
python -m src.training.train_simplification
```

### 3. Evaluation, Baselines & Efficiency Benchmarks
```powershell
python -m src.evaluation.baseline_comparison --medal-limit 150 --offline
pytest tests/ -v
```

### 4. Offline Inference (Demo & Streamlit App)
Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (after initial caching) to guarantee zero network calls:
```powershell
python demo.py
streamlit run app.py
```

---

## Known Limitations

- **Hardware Ceiling for 7B Comparison:** On a 4 GB VRAM / 8 GB RAM workstation, `Qwen2.5-7B-Instruct` (Baseline 2) exceeds local memory and requires a 12+ GB Colab/Kaggle runtime to evaluate.
- **Hindi Readability:** English syllable formulas (Flesch-Kincaid) are not valid for Devanagari Hindi; Hindi quality relies on safety preservation checks, Devanagari script metrics, and human clinician review.
- **Confidence Calibration:** Sequence token probability is a heuristic proxy for flagging uncertain outputs to clinicians, not a clinical correctness guarantee.
