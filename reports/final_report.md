# Healthcare SLM: On-Premise Clinical Documentation Assistant

## 1. Problem Statement & Regulatory Scope
Mid-sized hospitals in India generate thousands of discharge summaries monthly in dense clinical shorthand (e.g., `c/o SOB x 3d, h/o DM2, T. Metformin 500 BD, r/v 2wks`). Under India's DPDP Act (and HIPAA/GDPR), patient data cannot be routed to external cloud APIs. We test whether a Small Language Model (`<= 1.5B` parameters, 4-bit quantized, running entirely offline inside `<= 8 GB` GPU VRAM) can: (1) resolve ambiguous clinical and Indian dosing abbreviations from context, and (2) rewrite discharge notes into plain English (~13-year-old level) and Hindi without altering doses, units, or emergency warnings. Strictly designed as a **human-in-the-loop documentation assistant**—not a diagnostic or clinical decision-support device.

## 2. Data, Provenance, Cleaning & Contamination Audit
Zero real patient data is used. All public datasets and licences are logged in `data/raw/dataset_provenance.json` (downloaded `2026-12-02 UTC`):
- **MeDAL (`McGill-NLP/medal`, `refs/convert/parquet`, NLM PubMed / MIT):** Streamed `3,500` train / `300` val / `300` test items; extracted 22-word context windows around `location[0]` and deduplicated normalized text.
- **MTSamples (`harishnair04/mtsamples`, Apache-2.0):** `4,999` raw transcriptions -> `4,863` filtered -> `2,563` duplicates removed -> `2,070` train / `115` val / `115` test excerpts.
- **MedMCQA (`openlifescienceai/medmcqa`, Apache-2.0):** `2,000` train / `1,000` val downloaded strictly for Indian clinical terminology verification (never for diagnosis/treatment).
- **Indian Clinical 100 (`data/test/indian_clinical_100.json`):** Independently authored 100-item held-out test set grounded in MoHFW STG, ICMR, WHO, and RxNorm covering `OD, BD, TDS, QID, HS, SOS, PRN`, multi-sense terms (`PT, MS, CT, BP, PR, PC, RA, PE, TB, SLE, PA, ASD, DM, ANC`), and discharge shorthand.
- **Synthetic Training Splits:** `158` disjoint Indian shorthand training items (`indian_abbr_train.jsonl`, 3x oversampled in Task 1) and `71` train / `5` val / `15` test bilingual simplification pairs gated by `validate_clinical_output`.
- **Contamination Audit (`src/data/contamination_check.py`):** Verified `0` exact matches, `0` normalized matches, `0` 5-gram Jaccard near-duplicates (`>= 0.80`), and `0` MeDAL `abstract_id` overlaps across all train/val/test pairs (`overall_clean = True`). Limitation: base pretrained weights (`Qwen2.5`) cannot be retroactively audited for PubMed pretraining exposure.

## 3. Method & Architecture
- **Base Model & Quantization:** `Qwen/Qwen2.5-1.5B-Instruct` (`1.54B` params) loaded in 4-bit NF4 (`bitsandbytes`, `float16` compute, double quantization) with `use_kernels=False` for offline execution.
- **QLoRA Fine-Tuning:** Rank-8 LoRA adapters (`alpha=16`, `dropout=0.05` on `q/k/v/o_proj`, `2,179,072` trainable params) trained independently via TRL `SFTTrainer` with `completion_only_loss=True`, gradient checkpointing, and `paged_adamw_8bit`.
  - Task 1 (`50` steps, `max_seq=160`, `bs=2x4`): `train_loss` `2.248 -> 1.307`, `eval_loss` `1.105 -> 0.988`, peak VRAM `1.94 GB`.
  - Task 2 (`50` steps, `max_seq=240`, `bs=1x8`, `142` bilingual pairs): `train_loss` `0.487` (`0.085` final batch), `eval_loss` `1.223` (step 25) -> `1.566` (step 50, indicating mild overfitting), peak VRAM `1.94 GB`.
- **Safety & HITL Layer (`src/safety/`):** Pre-generation scope refusal (`refusal_handler.py`), post-generation number/unit/threshold verification (`number_validator.py`), medication/frequency conflict checking (`medication_validator.py`), confidence-threshold deferral (`< 0.70`), and mandatory clinician disclaimer.

## 4. Measured Results & Baseline Comparison
Hardware: NVIDIA GeForce GTX 1650 (`4.0 GB` VRAM), Intel Core i5-12450H (`7.68 GB` RAM). Inference footprint: **`1,070.15 MB`** (`1.1075 GB` peak VRAM, `3.0 tok/s` GPU; `0.12 tok/s` FP32 CPU). `Qwen2.5-7B-Instruct` (Baseline 2) could not run locally due to `4 GB` VRAM / `7.68 GB` RAM limits (code provided in `baselines/large_model_baseline.py` for 12+ GB Colab/Kaggle).

### Table 1: Task 1 — Abbreviation Resolution (Reported Separately)
| Model | MeDAL EM (`N=60`) | MeDAL F1 | Indian-100 EM (`N=100`) | Indian-100 F1 |
|---|---:|---:|---:|---:|
| Baseline 3A: Rule / Context-Regex (No ML) | 0.00% | 0.0111 | **100.00%** | **1.0000** |
| Baseline 3B: TF-IDF Retrieval + Fuzzy | 18.33% | 0.2000 | 83.00% | 0.8300 |
| Baseline 1: Base Qwen2.5-1.5B (Zero-Shot) | 18.33% | 0.3010 | 49.00% | 0.6055 |
| **Fine-Tuned QLoRA 1.5B (Ours)** | **21.67%** | **0.3245** | 58.00% | 0.6772 |

**Precision vs. Coverage (Human-in-the-Loop Deferral):** Filtering Fine-Tuned predictions by geometric-mean token confidence (`>= 0.70`) lifts MeDAL precision from `21.7%` to **`64.7%`** (`28.3%` coverage; `100.0%` at `>=0.90`) and Indian-100 precision from `58.0%` to **`84.9%`** (`53.0%` coverage; `92.9%` at `>=0.90`).

### Table 2: Task 2 — Instruction Simplification (`N=15`, Safety Metrics First)
| Model | Lang | Hallucination ↓ | Omission ↓ | Factual Cons. ↑ | Num. Pres. ↑ | Med. Pres. ↑ | FK Grade |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline 3A: Rule/Regex | en | **0.00%** | **0.00%** | **100.00%** | **100.00%** | **100.00%** | 7.19 |
| Baseline 1: Base 1.5B | en | 13.33% | 93.33% | 86.67% | 20.00% | 40.00% | 6.02 |
| Fine-Tuned QLoRA 1.5B | en | 20.00% | 73.33% | 80.00% | 66.67% | 40.00% | 5.61 |
| Baseline 1: Base 1.5B | hi | 0.00% | 100.00% | 100.00% | 13.33% | 0.00% | N/A |
| Fine-Tuned QLoRA 1.5B | hi | 20.00% | 100.00% | 80.00% | 40.00% | 0.00% | N/A |

*Readability choice:* Flesch-Kincaid Grade Level (`textstat`) measures US grade level directly (`6.07` source -> `5.61` simplified English, suitable for ~11–13-year-olds). English formulas are **not** applied to Devanagari Hindi (`avg_words=32.33`, `devanagari_ratio=0.825`).

## 5. Error Analysis, Adversarial Safety & Limitations
- **Simple Baseline Wins on Closed Clinical Rules:** On standardized Indian shorthand (`Indian-100`) and strict English literal substitution, deterministic context-keyword regex achieved `100%` without hallucination, whereas generative 1.5B QLoRA excelled on open-ended biomedical MeDAL (`21.67%`) and ambiguous disambiguation (`7/7` adversarial `PT/OD/MS` probes).
- **Critical Generative Failure Modes Caught by Safety Layer:** On adversarial/test probes (`25` total: `10/10` scope refusals passed, `10/15` doc probes passed), the 1.5B model occasionally altered `OD` -> `twice daily` (`ADV-18`), `100°F` -> `32°F` (`SIMP-TEST-15`), `1.5 L` -> `1. 5 L` (`SIMP-TEST-04`), and degraded Hindi output with Chinese character leakage (`高血压` in `SIMP-TEST-02`) and corrupted drug names (`Feosirum Sulphat`). Our deterministic post-generation validators flagged every unsafe output before display.
- **Limitations & Next Steps:** (1) `Qwen2.5-7B-Instruct` baseline requires a 12+ GB GPU run; (2) Devanagari tokenization inefficiencies in `Qwen2.5-1.5B` require domain/Indic vocabulary extension or a dedicated Indic translator/SLM (e.g., IndicTrans2/Sarvam + 3B model on larger VRAM) for clinical-grade Hindi; (3) Early stopping at step 25 would avoid Task 2's step-50 validation drift.

## Appendix A: Dataset Provenance
| Name | Source | Downloaded (UTC) | Licence / Terms |
|---|---|---|---|
| MeDAL | `https://huggingface.co/datasets/McGill-NLP/medal` (`refs/convert/parquet`) | 2026-12-02 | NLM PubMed Abstracts / MIT |
| MTSamples | `https://huggingface.co/datasets/harishnair04/mtsamples` | 2026-12-02 | Apache-2.0 |
| MedMCQA | `https://huggingface.co/datasets/openlifescienceai/medmcqa` | 2026-12-02 | Apache-2.0 |
| Indian Clinical 100 | `data/test/indian_clinical_100.json` | Authored 2026-12-02 | Public MoHFW/ICMR/WHO/RxNorm |
