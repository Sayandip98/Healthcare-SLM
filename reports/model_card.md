# Model Card — Healthcare SLM (On-Premise Clinical Documentation Assistant)

## Model Details
- **Model Name:** Healthcare SLM (`Qwen2.5-1.5B-Instruct` + Task-Specific 4-bit QLoRA Adapters)
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` unquantized parameters; Apache-2.0 Licence)
- **Adapters (rank-8 QLoRA on `q_proj, k_proj, v_proj, o_proj`):**
  - `models/qwen2.5-1.5b-abbr-qlora` — Task 1: Contextual Clinical Abbreviation Resolution (`2,179,072` trainable params; `50` steps, `train_loss=1.3067`, `eval_loss=0.9883`)
  - `models/qwen2.5-1.5b-simplify-qlora` — Task 2: Bilingual Clinical Instruction Simplification (`2,179,072` trainable params; `50` steps, `train_loss=0.4867`, `eval_loss=1.566`)
- **Quantization & Footprint:** 4-bit NormalFloat (`nf4`, `bitsandbytes`, `float16` compute, double quantization). Quantized inference footprint: `1,070.15 MB`; peak inference VRAM: `1.1075 GB` (`1.1387 GB` reserved); peak training VRAM: `1.9436 GB` on NVIDIA GeForce GTX 1650 (`4.0 GB` VRAM).
- **Measured Latency:** `3.0 tok/s` on GTX 1650 (4-bit GPU); `0.12 tok/s` on Intel Core i5-12450H CPU (FP32, `5,888.8 MB`).

## Intended Use & Scope
- **Intended Users:** Hospital discharge coordinators and supervising clinicians in human-in-the-loop documentation workflows.
- **Intended Tasks:** (1) Context-sensitive expansion of ambiguous clinical/Indian shorthand (`PT`, `OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`); (2) Plain-language rewriting of clinician-authored discharge instructions in English and Hindi while strictly preserving numbers, units, drug names, frequencies, and red-flag warnings.

## Out-of-Scope & Prohibited Uses
- **NOT a Medical Device or CDSS:** Prohibited for diagnosis, treatment or medication recommendation, dose calculation, or drug-interaction/contraindication checking. Out-of-scope queries are refused (`10/10` adversarial refusal tests passed).
- **Mandatory Clinician Review:** Every output displays the clinician-review warning; low-confidence (`< 0.70`) or safety-flagged outputs require human correction before patient delivery.

## Training Data & Contamination Audit
- **Task 1:** `McGill-NLP/medal` (`3,000` train / `40` val) + `158` synthetic Indian shorthand examples (3x oversampled; strictly disjoint from `data/test/indian_clinical_100.json`).
- **Task 2:** `71` safety-validated bilingual pairs (`142` bilingual SFT examples) grounded in Indian discharge conventions and MTSamples structures. Zero real patient data. `contamination_report.json`: `overall_clean=true` (`0` exact/normalized/5-gram/abstract_id leaks).

## Measured Evaluation Results
- **Task 1 (Exact-Match Accuracy):**
  - `MeDAL Test (N=60)`: Fine-Tuned `21.67%` (F1 `0.3245`) vs Base 1.5B `18.33%` vs TF-IDF Retrieval `18.33%` vs Rule/Regex `0.00%`. At confidence `>=0.90`, precision reaches `100.0%` (`5.0%` coverage).
  - `Indian-100 Test (N=100)`: Rule/Regex `100.0%` vs TF-IDF Retrieval `83.0%` vs Fine-Tuned `58.0%` (F1 `0.6772`) vs Base 1.5B `49.0%`. At confidence `>=0.70`, precision rises to `84.91%` (`53.0%` coverage).
- **Task 2 (Simplification, `N=15`):**
  - `English`: Fine-Tuned Hallucination `20.0%`, Omission `73.33%`, Factual Consistency `80.0%`, Number Pres. `66.67%` (up from `20.0%` Base), Emergency Pres. `100.0%`, FK Grade `5.61` (vs Rule/Regex `0.0%` hallucination/omission, FK `7.19`).
  - `Hindi`: Fine-Tuned Hallucination `20.0%`, Omission `100.0%`, Number Pres. `40.0%` (up from `13.33%` Base), Med Pres. `0.0%`.
- **7B Baseline Status:** Not run locally (`4.0 GB` VRAM / `7.68 GB` RAM insufficient for `Qwen2.5-7B-Instruct`).

## Known Failure Modes
1. **Dosing Frequency Drift:** Small 1.5B generative decoders occasionally alter `OD`->`twice daily` or `QID`->`twice daily` (`ADV-18`, `SIMP-TEST-07`); deterministic `medication_validator` and `number_validator` catch these post-generation.
2. **Hindi Script & Drug-Name Degradation:** Under 1.5B capacity and general Qwen tokenization, Hindi outputs exhibit Devanagari corruption, drug-name mistransliteration, and Chinese token leakage (`高血压`), triggering `safety_passed=False` flags.
3. **Abbreviation Paraphrase Variance:** Valid clinical paraphrases (`"three times a day"` vs `"Three Times Daily"`) count against strict exact-match on Indian-100.
