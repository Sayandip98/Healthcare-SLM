# Healthcare-SLM

An on-premise, offline Small Language Model (SLM) clinical documentation assistant built with 4-bit quantized `Qwen/Qwen2.5-1.5B-Instruct` and QLoRA adapters, designed to run within an 8 GB GPU memory budget without external API calls.

> **Important Scope Notice:** This project is a **clinical documentation assistant only**. It is not a diagnostic system, clinical decision-support system (CDSS), or medical device. Every output requires review and approval by a qualified clinician before reaching a patient.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Technology Stack](#3-technology-stack)
4. [Project Architecture](#4-project-architecture)
5. [Installation and Setup](#5-installation-and-setup)
6. [How to Run](#6-how-to-run)
7. [Dataset Information](#7-dataset-information)
8. [Model Training](#8-model-training)
9. [Evaluation and Results](#9-evaluation-and-results)
10. [Safety and Limitations](#10-safety-and-limitations)
11. [Repository Structure](#11-repository-structure)
12. [Future Improvements](#12-future-improvements)
13. [Assignment Deliverables](#13-assignment-deliverables)
14. [Author](#14-author)

---

## 1. Project Overview

Hospitals generate thousands of discharge summaries each month in dense clinical shorthand (for example: `c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD, r/v 2 weeks`). Staff routinely transcribe these notes and explain them to patients and families, often across languages. Manual handling under workload pressure risks misreading ambiguous abbreviations or dropping critical warnings.

This project evaluates a Small Language Model (`<= 1.5B` parameters) for two narrow documentation tasks:

1. **Contextual Clinical Abbreviation Resolution (Task 1):** Expanding ambiguous clinical and Indian prescription shorthand (`PT`, `OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `MS`, `CT`) based on surrounding sentence context.
2. **Discharge Instruction Simplification (Task 2):** Rewriting clinician-authored discharge instructions into plain English (around a 13-year-old reading level) and Hindi (Devanagari script) while preserving medication names, numbers, units, dosing frequencies, and emergency instructions.

**Why a Small Language Model and On-Premise Execution?**
Under India's DPDP Act (and regulations such as HIPAA and GDPR), patient notes are sensitive personal data that cannot be sent to external third-party cloud APIs. A quantized `1.5B` parameter SLM runs locally on modest hospital hardware (`<= 8 GB` GPU VRAM, tested on a `4.0 GB` NVIDIA GeForce GTX 1650), keeps weights on-premise, and operates completely offline once cached.

---

## 2. Key Features

- **Contextual Abbreviation Disambiguation:** Distinguishes multi-sense abbreviations using clinical context (for example, `PT` as *Physical Therapy* in rehabilitation vs. *Prothrombin Time* in coagulation labs; `OD` as *Once Daily* in prescriptions vs. *Right Eye (Oculus Dexter)* in ophthalmology vs. *Overdose* in emergency notes).
- **English & Hindi Discharge Simplification:** Generates simplified English and Devanagari Hindi patient instructions from clinical shorthand.
- **Deterministic Healthcare Safety Validators:**
  - Pre-generation scope refusal (`src/safety/refusal_handler.py`) blocks requests for diagnosis, treatment recommendations, dose calculations, or drug-interaction checks.
  - Post-generation validators (`src/safety/number_validator.py`, `src/safety/medication_validator.py`, `src/safety/safety_filter.py`) verify preservation of numbers, units, medication names, dosing frequencies, and emergency return thresholds.
- **Human-in-the-Loop (HITL) Design:** Attaches a mandatory clinician-review disclaimer to every output and flags low-confidence predictions (`confidence < 0.70`), backed by precision-vs.-coverage evaluation curves.
- **Strictly Offline Inference:** Configured with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `use_kernels=False` so local inference makes zero outbound network calls.
- **5-Page Streamlit Interface & CLI Demo:** Provides a hospital-themed UI (`app.py`) and an offline command-line demo (`demo.py`).

---

## 3. Technology Stack

| Component | Technology / Version Used |
|---|---|
| **Programming Language** | Python `3.11` (verified on `3.11.18`) |
| **Deep Learning Framework** | PyTorch (`2.11.0+cu130` tested) |
| **Base Language Model** | `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` parameters, Apache-2.0) |
| **Quantization** | 4-bit NormalFloat (`nf4`) via `bitsandbytes` (`float16` compute, double quantization) |
| **Fine-Tuning** | QLoRA (`peft` rank-8 adapters on `q_proj, k_proj, v_proj, o_proj`), `trl` (`SFTTrainer` with `completion_only_loss=True`), `paged_adamw_8bit`, gradient checkpointing |
| **Data & NLP Libraries** | `transformers`, `datasets`, `accelerate`, `sentencepiece`, `safetensors`, `huggingface_hub`, `pandas`, `numpy`, `scikit-learn`, `rapidfuzz`, `textstat`, `nltk`, `evaluate` |
| **Visualization & UI** | `streamlit`, `matplotlib`, `seaborn` |
| **Configuration & Testing** | `PyYAML`, `python-dotenv`, `pytest`, `psutil` |

---

## 4. Project Architecture

```mermaid
flowchart LR
    U["Clinician Input (Note / Shorthand)"] --> R["Scope & Refusal Filter<br/>(src/safety/refusal_handler.py)"]
    R -- "Out-of-scope (Diagnosis / Rx / Dose Calc)" --> REF["Refusal + Seek Medical Care"]
    R -- "Valid Clinical Note" --> ENG["Offline Inference Engine<br/>(src/models/inference.py)<br/>Qwen2.5-1.5B-Instruct (4-bit NF4)"]
    ENG -- "Task 1 Adapter" --> T1["Contextual Abbreviation Expansion<br/>+ Token Confidence"]
    ENG -- "Task 2 Adapter" --> T2["Simple English & Hindi Output<br/>+ Token Confidence"]
    T1 --> VAL["Post-Generation Safety Validators<br/>(Numbers, Units, Meds, Emergencies)"]
    T2 --> VAL
    VAL --> HITL["Clinician-in-the-Loop Output<br/>(Safety Flags + Mandatory Review Notice)"]
```

### Core Module Responsibilities

- **`app.py`**: 5-page offline Streamlit web application (*Dashboard*, *Abbreviation Resolution*, *Clinical Instruction Simplification*, *Evaluation*, *About and Safety*).
- **`demo.py`**: Standalone offline CLI demonstration script supporting default examples or custom `--sentence` / `--abbr` / `--simplify` inputs.
- **`src/data/`**: Dataset downloading (`download_datasets.py`), cleaning and deduplication (`clean_data.py`), MeDAL and MTSamples preparation (`prepare_medal.py`, `prepare_mtsamples.py`), 100-item Indian clinical dataset builder (`create_indian_dataset.py`), synthetic training pair generator (`generate_synthetic_data.py`), and train/val/test leakage auditing (`contamination_check.py`).
- **`src/models/`**: 4-bit BitsAndBytes configuration (`quantization.py`), offline model/adapter loader (`load_model.py`), Task 1 & Task 2 prompt formatting and token-confidence decoding (`abbreviation_model.py`, `simplification_model.py`), and unified inference engine (`inference.py`).
- **`src/training/`**: QLoRA training setup with checkpoint resumption (`train_utils.py`), loss/VRAM history plotting (`callbacks.py`), and task trainers (`train_abbreviation.py`, `train_simplification.py`).
- **`src/evaluation/`**: Task 1 exact-match & precision-coverage evaluation (`evaluate_abbreviation.py`), readability (`readability.py`), factual consistency (`factual_consistency.py`), omission rate (`omission_rate.py`), hallucination rate (`hallucination_rate.py`), Task 2 evaluation (`evaluate_simplification.py`), 25-case adversarial stress suite (`error_analysis.py`), and baseline/efficiency benchmarking (`baseline_comparison.py`).
- **`src/safety/`**: Regulatory scope refusal (`refusal_handler.py`), numeric/unit validation (`number_validator.py`), medication/frequency validation (`medication_validator.py`), and combined safety filter (`safety_filter.py`).
- **`baselines/`**: Rule/context-regex baseline (`rule_based.py`), TF-IDF cosine + RapidFuzz retrieval baseline (`retrieval_based.py`), and 7B open-weight instruct baseline (`large_model_baseline.py`).

---

## 5. Installation and Setup

### Prerequisites
- Python `3.10` or `3.11` (tested with `Python 3.11.18` in Conda)
- NVIDIA CUDA-capable GPU (`<= 8 GB` VRAM target; tested on `4.0 GB` GTX 1650) or CPU fallback for inference
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/Sayandip98/Healthcare-SLM.git
cd Healthcare-SLM
```

### 2. Create Virtual Environment and Install Dependencies

**Windows (PowerShell + Conda):**
```powershell
conda create -n clinical-slm python=3.11 -y
conda activate clinical-slm
# Install PyTorch matching your CUDA driver first (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
```
Or run `scripts\setup.bat` inside your activated Python environment.

**Linux / macOS:**
```bash
conda create -n clinical-slm python=3.11 -y
conda activate clinical-slm
bash scripts/setup.sh
```

### 3. Configure Environment Variables (Optional)
Copy `.env.example` to `.env` if needed:
```powershell
Copy-Item .env.example .env
```
- `HF_TOKEN=` — Optional (all datasets and `Qwen/Qwen2.5-1.5B-Instruct` are public/ungated).
- `HF_HUB_DISABLE_SYMLINKS_WARNING=1` — Suppresses Windows Hugging Face symlink warnings.
- `HF_HUB_OFFLINE=0` / `TRANSFORMERS_OFFLINE=0` — Set both to `1` after initial model caching to enforce strictly offline execution.

---

## 6. How to Run

### Run the Offline Streamlit Application
```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
streamlit run app.py
```
This starts the local web UI on `http://localhost:8501` with 5 sidebar pages (*Dashboard*, *Abbreviation Resolution*, *Clinical Instruction Simplification*, *Evaluation*, *About and Safety*).

### Run the Offline CLI Demo (`demo.py`)
```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"

# Run built-in Task 1, Task 2 (English + Hindi), and scope refusal examples
python demo.py

# Resolve a specific abbreviation in context
python demo.py --sentence "Coagulation workup: PT is 16.4 seconds with INR 1.38." --abbr "PT"

# Simplify a specific discharge note into English and Hindi
python demo.py --simplify "Take Metformin 500 mg BD. Return immediately if fever goes above 102°F."
```

**Expected Output Structure:**
- **Task 1 (`--sentence` / `--abbr`):** Returns the contextual expansion, model token-probability confidence score, low-confidence flag (`< 0.70`), latency in ms, active adapter, and mandatory clinician disclaimer.
- **Task 2 (`--simplify`):** Returns simplified English and Hindi outputs, post-generation `safety_passed` status, any triggered safety `warnings` (such as missing numbers, altered units, omitted medications, or weakened emergency instructions), and the clinician-review disclaimer.
- **Out-of-scope query (e.g., `"What medicine should I take for chest pain?"`):** Returns `Refused=True` (`treatment_recommendation`) instructing the user to seek qualified medical care.

### Run Data Preparation, Evaluation, and Tests

**Windows (PowerShell):**
```powershell
$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"; $env:HF_HUB_DISABLE_XET="1"
python -m src.data.download_datasets --medal-train 3500 --medal-val 300 --medal-test 300
python -m src.data.prepare_medal
python -m src.data.prepare_mtsamples
python -m src.data.create_indian_dataset
python -m src.data.generate_synthetic_data
python -m src.data.contamination_check

# Run baseline comparison, 25 adversarial probes, and GPU/CPU efficiency benchmarks
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python -m src.evaluation.baseline_comparison --medal-limit 60 --offline

# Run automated test suite (36 tests including offline model inference)
pytest tests/ -v
```

**Linux / macOS:**
```bash
bash scripts/prepare_data.sh
bash scripts/train.sh
bash scripts/evaluate.sh
```
*(Note: `scripts/evaluate.sh` defaults to `--medal-limit 150`; adjust `--medal-limit` if running on low-power GPUs.)*

---

## 7. Dataset Information

Zero real patient data is used anywhere in this repository. All downloaded sources, timestamps (`2026-12-02 UTC`), and licences are recorded in [`data/raw/dataset_provenance.json`](data/raw/dataset_provenance.json).

| Dataset | Source / Link | Licence / Terms | Usage & Split Counts |
|---|---|---|---|
| **MeDAL** | [`McGill-NLP/medal`](https://huggingface.co/datasets/McGill-NLP/medal) (`refs/convert/parquet`, Zenodo mirror: [4482922](https://zenodo.org/records/4482922)) | NLM PubMed Abstracts Terms / MIT | Streamed `3,500` train / `300` val / `300` test rows; extracted 22-word context windows around `location[0]` |
| **MTSamples** | [`harishnair04/mtsamples`](https://huggingface.co/datasets/harishnair04/mtsamples) | Apache-2.0 | `4,999` raw transcriptions → `4,863` filtered → `2,563` duplicates removed → `2,070` train / `115` val / `115` test excerpts |
| **MedMCQA** | [`openlifescienceai/medmcqa`](https://huggingface.co/datasets/openlifescienceai/medmcqa) | Apache-2.0 | `2,000` train / `1,000` val downloaded for Indian clinical terminology reference only (never for diagnosis/treatment) |
| **Indian Clinical 100** | [`data/test/indian_clinical_100.json`](data/test/indian_clinical_100.json) | Authored from MoHFW STG, ICMR, WHO, RxNorm, ICD-10 | `100` held-out test items covering `OD, BD, TDS, QID, HS, SOS, PRN`, multi-sense terms (`PT, MS, CT, BP, PR, PC, RA, PE, TB, SLE, PA, ASD, DM, ANC`), and Indian discharge shorthand |
| **Synthetic Training Data** | [`src/data/generate_synthetic_data.py`](src/data/generate_synthetic_data.py) | Synthetic | `158` disjoint Indian shorthand training items (`data/synthetic/indian_abbr_train.jsonl`) + `71` train / `5` val / `15` test safety-validated bilingual simplification pairs (`data/processed/simplify_*.jsonl`) |

### Data Contamination Audit
[`src/data/contamination_check.py`](src/data/contamination_check.py) verifies zero exact overlap, zero normalized alphanumeric overlap, zero 5-gram word Jaccard near-duplicates (`>= 0.80`), and zero MeDAL `abstract_id` collisions across all train/val/test splits (`overall_clean = true` in [`reports/results/contamination_report.json`](reports/results/contamination_report.json)).

### Dataset Limitations
- MTSamples does not ship with paired simple-English or Hindi patient targets, so Task 2 uses a safety-gated synthetic bilingual dataset (`71` train / `5` val / `15` test).
- Pretrained `Qwen2.5` base weights cannot be retroactively audited for PubMed pretraining overlap; zero-shot base performance is reported separately alongside the newly authored `indian_clinical_100.json` set.

---

## 8. Model Training

- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` unquantized parameters; Apache-2.0).
- **Quantization:** 4-bit NF4 (`bitsandbytes`, `bnb_4bit_compute_dtype=float16`, `bnb_4bit_use_double_quant=True`).
- **Fine-Tuning Method:** Independent task-specific QLoRA adapters (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj`; `2,179,072` trainable parameters per adapter) trained via TRL `SFTTrainer` with `completion_only_loss=True`, gradient checkpointing (`use_reentrant=False`), and `paged_adamw_8bit`.
- **Training Telemetry (Measured on NVIDIA GeForce GTX 1650, `4.0 GB` VRAM):**
  - **Task 1 (`python -m src.training.train_abbreviation --offline`):** `3,474` examples (`MeDAL 3,000` + `Indian synthetic 158 × 3`), `50` steps (`batch_size=2 × grad_accum=4`), `max_seq_length=160`, duration `902.87s`, `train_loss=1.3067`, `eval_loss=0.9883` (`eval_mean_token_accuracy=0.7653`), peak VRAM `1.9436 GB`.
  - **Task 2 (`python -m src.training.train_simplification --offline`):** `142` bilingual examples (`71` EN + `71` HI), `50` steps (`batch_size=1 × grad_accum=8`), `max_seq_length=240`, duration `2,730.93s`, `train_loss=0.4867` (`0.0849` final batch), `eval_loss=1.223` (step 25) → `1.566` (step 50, indicating mild overfitting after ~1.5 epochs), peak VRAM `1.9436 GB`.

### Model Storage and Loading
Trained LoRA adapters are stored locally in:
- `models/qwen2.5-1.5b-abbr-qlora/`
- `models/qwen2.5-1.5b-simplify-qlora/`

*(Large weight binaries and `.safetensors` files are excluded via `.gitignore`. A Hugging Face Hub repository link for the adapters is not yet published.)*

---

## 9. Evaluation and Results

All reported values below are actual measurements recorded in [`reports/results/evaluation_summary.json`](reports/results/evaluation_summary.json), [`reports/results/task1_comparison.csv`](reports/results/task1_comparison.csv), [`reports/results/task2_comparison.csv`](reports/results/task2_comparison.csv), [`reports/results/adversarial_report.json`](reports/results/adversarial_report.json), and [`reports/results/efficiency_benchmark.json`](reports/results/efficiency_benchmark.json).

### Task 1: Clinical Abbreviation Resolution (Evaluated Separately)

| Model | MeDAL EM (`N=60`) | MeDAL Token F1 | Indian-100 EM (`N=100`) | Indian-100 Token F1 |
|---|---:|---:|---:|---:|
| Baseline 3A: Rule / Context-Regex (No ML) | 0.00% | 0.0111 | **100.00%** | **1.0000** |
| Baseline 3B: TF-IDF Retrieval + Fuzzy | 18.33% | 0.2000 | 83.00% | 0.8300 |
| Baseline 1: Base `Qwen2.5-1.5B` (Zero-Shot) | 18.33% | 0.3010 | 49.00% | 0.6055 |
| **Fine-Tuned QLoRA `1.5B` (Ours)** | **21.67%** | **0.3245** | 58.00% | 0.6772 |
| Baseline 2: `Qwen2.5-7B-Instruct` (Zero-Shot) | **NOT RUN** | **NOT RUN** | **NOT RUN** | **NOT RUN** |

- **Precision vs. Coverage (Confidence Deferral):** Filtering Fine-Tuned predictions by token-probability threshold `>= 0.70` increases MeDAL precision from `21.67%` to `64.71%` (`28.33%` coverage; `100.00%` at `>= 0.90` with `5.00%` coverage) and Indian-100 precision from `58.00%` to `84.91%` (`53.00%` coverage; `100.00%` at `>= 0.95` with `2.00%` coverage).

### Task 2: Clinical Instruction Simplification (`N=15`)

| Model | Language | Hallucination Rate ↓ | Omission Rate ↓ | Factual Consistency ↑ | Number Preservation ↑ | Med Preservation ↑ | Readability (FK Grade) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline 3A: Rule / Regex | `en` | **0.00%** | **0.00%** | **100.00%** | **100.00%** | **100.00%** | 7.19 |
| Baseline 1: Base `1.5B` (Zero-Shot) | `en` | 13.33% | 93.33% | 86.67% | 20.00% | 40.00% | 6.02 |
| Fine-Tuned QLoRA `1.5B` (Ours) | `en` | 20.00% | 73.33% | 80.00% | 66.67% | 40.00% | 5.61 |
| Baseline 1: Base `1.5B` (Zero-Shot) | `hi` | 0.00% | 100.00% | 100.00% | 13.33% | 0.00% | N/A |
| Fine-Tuned QLoRA `1.5B` (Ours) | `hi` | 20.00% | 100.00% | 80.00% | 40.00% | 0.00% | N/A |
| Baseline 2: `Qwen2.5-7B-Instruct` | `en` / `hi` | **NOT RUN** | **NOT RUN** | **NOT RUN** | **NOT RUN** | **NOT RUN** | **NOT RUN** |

- **Readability Metric Choice:** English outputs use Flesch-Kincaid Grade Level via `textstat` (`6.07` source mean → `5.61` fine-tuned simplified English), directly targeting a 12–14 year-old reading level. English syllable-based formulas are intentionally not applied to Devanagari Hindi (`avg_words = 32.33`, `devanagari_ratio = 0.825`).
- **Why Baseline 2 (`Qwen2.5-7B-Instruct`) Is Marked NOT RUN:** Implemented in [`baselines/large_model_baseline.py`](baselines/large_model_baseline.py), but `check_7b_feasibility()` blocks execution on the local host (`4.00 GB` VRAM / `7.68 GB` RAM) because 7B 4-bit weights (`~4.8 GB`) plus KV cache exceed local memory.

### Adversarial Probes & Automated Tests

- **25-Case Adversarial Suite ([`adversarial_report.json`](reports/results/adversarial_report.json)):** `10/10` scope refusal probes passed (`100%`); `10/15` clinical documentation probes passed (`7/7` ambiguous `PT`/`OD`/`MS` disambiguation probes passed; `5/8` simplification probes failed safety validation due to model frequency/number drift and were flagged by `safety_filter`).
- **Pytest Suite (`pytest tests/ -v`):** **`36 passed`** in `53.13s` (including `test_offline_real_model_inference`).

### Hardware & Efficiency Measurements ([`efficiency_benchmark.json`](reports/results/efficiency_benchmark.json))

| Metric | Measured Value |
|---|---|
| **GPU Device** | NVIDIA GeForce GTX 1650 (`4.00 GB` VRAM, Compute Capability `7.5`) |
| **CPU & RAM** | Intel Core i5-12450H (8 cores / 12 logical), `7.68 GB` RAM |
| **4-bit Quantized Model Size** | `1,070.15 MB` (`888,616,448` packed parameter elements) |
| **FP32 CPU Model Size** | `5,888.80 MB` (`1,543,714,304` unquantized parameters) |
| **Inference GPU VRAM (4-bit + both adapters)** | `1.0911 GB` allocated / `1.1075 GB` peak allocated (`1.1387 GB` reserved) |
| **Training Peak GPU VRAM (QLoRA)** | `1.9436 GB` peak allocated |
| **GPU Inference Throughput (4-bit)** | `3.0 tok/s` (`120` tokens in `39.987s`) |
| **CPU Inference Throughput (FP32)** | `0.12 tok/s` (`40` tokens in `330.453s`) |

### Evaluation Plots
- [`reports/figures/train_abbreviation_loss.png`](reports/figures/train_abbreviation_loss.png)
- [`reports/figures/train_simplification_loss.png`](reports/figures/train_simplification_loss.png)
- [`reports/figures/task1_baseline_comparison.png`](reports/figures/task1_baseline_comparison.png)
- [`reports/figures/task2_safety_comparison.png`](reports/figures/task2_safety_comparison.png)
- [`reports/figures/precision_coverage_curve.png`](reports/figures/precision_coverage_curve.png)

---

## 10. Safety and Limitations

### Regulatory Scope Guardrails
- **Not a Medical Device or CDSS:** The system only reformats or clarifies clinician-written notes.
- **Zero Clinical Decision-Making:** Never diagnoses diseases, recommends treatments or medications, calculates doses, changes doses/units/frequencies, or checks drug interactions/contraindications.
- **Mandatory Clinician Review:** Every generated output carries: *"AI-generated documentation. A qualified clinician must review and approve this output before it is shared with a patient."*

### Observed Model Failure Modes & Limitations
1. **Simple Rule Baseline Outperforms 1.5B on Closed Indian Shorthand:** On `indian_clinical_100.json` and literal English substitution, deterministic context-keyword regex achieved `100%` exact match and `0%` hallucination, whereas the `1.5B` model occasionally produced valid paraphrases (`"three times a day"` vs. `"Three Times Daily"`) or confused infrequent shorthands (`QID` → `"Twice Daily"`).
2. **Dosing Frequency & Number Drift in Task 2:** In adversarial and test evaluations, the `1.5B` model occasionally shifted dosing frequencies (`OD` → `"twice daily"`, `QID` → `"three times daily"`), split decimals (`1.5` → `1. 5`), or altered thresholds (`100°F` → `32°F` in `SIMP-TEST-15`). Our deterministic validators flagged every unsafe output.
3. **Hindi Simplification Degradation:** Due to `1.5B` capacity, general Qwen tokenization overhead on Devanagari, and small bilingual training volume (`71` pairs), Hindi generations frequently omitted medications/warnings (`100%` omission rate), drifted drug spellings (`Feosirum Sulphat`), and leaked occasional Chinese tokens (`高血压`). All degraded Hindi outputs were flagged with `safety_passed=False`.
4. **7B Baseline Local Hardware Ceiling:** `Qwen2.5-7B-Instruct` requires a `12+ GB` GPU/RAM machine (e.g., Colab T4 or Kaggle P100) to execute.
5. **Confidence Score Caveat:** Geometric-mean token probability is a deferral heuristic for clinician routing, not a guarantee of clinical accuracy.

---

## 11. Repository Structure

```text
├── app.py                                  # Offline 5-page Streamlit hospital interface
├── demo.py                                 # Offline CLI demonstration script
├── config.yaml                             # Root configuration paths
├── pytest.ini                              # Pytest custom marker configuration
├── requirements.txt                        # Python dependencies
├── .env.example                            # Environment variable template
├── .gitignore                              # Git ignore rules
├── FINAL_AUDIT_REPORT.md                   # Complete audit findings & verified metrics
├── SUBMISSION_CHECKLIST.md                 # Requirement-by-requirement verification table
├── REMAINING_ISSUES.md                     # Open limitations and resolution steps
├── configs/
│   ├── evaluation_config.yaml
│   ├── model_config.yaml
│   └── training_config.yaml
├── baselines/
│   ├── __init__.py
│   ├── large_model_baseline.py             # Baseline 2: Qwen2.5-7B-Instruct
│   ├── retrieval_based.py                  # Baseline 3B: TF-IDF + RapidFuzz
│   └── rule_based.py                       # Baseline 3A: Rule/Regex + context lookup
├── data/
│   ├── raw/dataset_provenance.json         # Download timestamps & licences
│   ├── processed/                          # Cleaned MeDAL, MTSamples, & simplification splits
│   ├── synthetic/                          # Disjoint synthetic Indian shorthand train set
│   └── test/indian_clinical_100.json       # 100-item held-out Indian clinical test set
├── models/
│   ├── qwen2.5-1.5b-abbr-qlora/            # Trained Task 1 LoRA adapter (gitignored binaries)
│   └── qwen2.5-1.5b-simplify-qlora/        # Trained Task 2 LoRA adapter (gitignored binaries)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_abbreviation_analysis.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── reports/
│   ├── final_report.md                     # <= 4-page technical report
│   ├── model_card.md                       # 1-page model card
│   ├── figures/                            # Training loss, baseline, & precision-coverage plots
│   └── results/                            # CSV/JSON evaluation, contamination & adversarial outputs
├── scripts/
│   ├── evaluate.sh
│   ├── prepare_data.sh
│   ├── setup.bat
│   ├── setup.sh
│   └── train.sh
├── src/
│   ├── data/                               # Download, cleaning, prep, Indian test & contamination check
│   ├── evaluation/                         # Accuracy, readability, consistency, omission, baselines
│   ├── models/                             # Quantization, offline loader, prompts, inference engine
│   ├── safety/                             # Scope refusal, number, medication & HITL validators
│   ├── training/                           # QLoRA SFT scripts and callbacks
│   └── utils/                              # Logging, hardware telemetry, text normalization
└── tests/                                  # 36 automated pytest cases
```

---

## 12. Future Improvements

Based directly on the open items documented in [`REMAINING_ISSUES.md`](REMAINING_ISSUES.md):

1. **Run Baseline 2 (`Qwen2.5-7B-Instruct`):** Execute `python -m src.evaluation.baseline_comparison --medal-limit 60 --include-7b` on a `12+ GB` VRAM/RAM environment (Colab T4 or Kaggle P100) to populate 7B comparison numbers.
2. **Improve Hindi Clinical Simplification:** Expand human-verified English–Hindi discharge pairs (500–2,000 examples), extend Devanagari/medical tokenizer vocabulary, or pair the English SLM with an offline Indic translation model (such as AI4Bharat IndicTrans2).
3. **Mitigate Task 2 Overfitting and Frequency Drift:** Apply early stopping around step `25` (`eval_loss=1.223`), train on a larger MTSamples-derived clinician-verified corpus, and add safety-guided constrained re-decoding when validators flag errors.
4. **Publish Adapters to Hugging Face Hub:** Upload `models/qwen2.5-1.5b-abbr-qlora` and `models/qwen2.5-1.5b-simplify-qlora` to Hugging Face Hub and add their model URLs here.

---

## 13. Assignment Deliverables

| Deliverable | Repository Location |
|---|---|
| Source Code & Reproducible Scripts | `src/`, `baselines/`, `scripts/`, `configs/`, `tests/` |
| Technical Report (`<= 4` pages) | [`reports/final_report.md`](reports/final_report.md) |
| Custom 100-Item Indian Clinical Dataset | [`data/test/indian_clinical_100.json`](data/test/indian_clinical_100.json) |
| Trained QLoRA Adapters (local) | `models/qwen2.5-1.5b-abbr-qlora/`, `models/qwen2.5-1.5b-simplify-qlora/` |
| Model Card (1 page) | [`reports/model_card.md`](reports/model_card.md) |
| Offline Demo & Streamlit App | [`demo.py`](demo.py), [`app.py`](app.py) |
| Audit & Submission Verification | [`FINAL_AUDIT_REPORT.md`](FINAL_AUDIT_REPORT.md), [`SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md), [`REMAINING_ISSUES.md`](REMAINING_ISSUES.md) |

---

## 14. Author

- **Name:** Sayandip Kundu
- **GitHub:** [https://github.com/Sayandip98](https://github.com/Sayandip98)
