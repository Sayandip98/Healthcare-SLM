# Data Contamination Check Report

**Overall Clean:** `True`
- MeDAL `abstract_id` overlap (Train vs Val): `0`
- MeDAL `abstract_id` overlap (Train vs Test): `0`

| Split Pair | Train N | Eval N | Exact | Normalized | Near-Dup (5-gram >=0.80) | Clean |
|---|---:|---:|---:|---:|---:|:---:|
| MeDAL Train vs MeDAL Val | 3500 | 300 | 0 | 0 | 0 | True |
| MeDAL Train vs MeDAL Test | 3500 | 300 | 0 | 0 | 0 | True |
| All Task-1 Train (MeDAL + Indian Synth) vs Indian 100 Test | 3658 | 100 | 0 | 0 | 0 | True |
| Simplification Train vs Val | 71 | 5 | 0 | 0 | 0 | True |
| Simplification Train vs Test | 71 | 15 | 0 | 0 | 0 | True |

## Methodology
Checked exact string equality, lowercased punctuation-stripped normalized equality, MeDAL PubMed abstract_id disjointness, and 5-gram word Jaccard similarity >= 0.80.

## Limitations
1) Short clinical boilerplate phrases (e.g. 'take 500 mg twice daily') share short 3-4 word spans; we use 5-gram Jaccard >= 0.80 to catch near-duplicate sentences rather than shared medical units. 2) Pretrained base models (Qwen2.5) may have seen PubMed abstracts during pretraining, which cannot be retroactively audited; therefore we evaluate zero-shot base-model performance as Baseline 1 and report our newly authored Indian 100-item set separately.
