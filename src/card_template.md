---
language: en
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: law-ai/InLegalBERT
datasets:
  - coastalcph/lex_glue
tags:
  - legal
  - contracts
  - india
  - clause-classification
metrics:
  - f1
  - accuracy
---

# Indian contract clause classifier (InLegalBERT)

Given one clause from a contract, this model says which of 14 clause types it is: {labels}.

It is [InLegalBERT](https://huggingface.co/law-ai/InLegalBERT) (BERT-base pre-trained on Indian court judgments), fine-tuned on US contract provisions from LEDGAR plus clauses taken from **public Indian government model contracts**. It is tested on Indian contracts of types it never saw in training.

**On the held-out Indian contracts it reaches macro-F1 {final_f1} and accuracy {final_acc}.**

All training data is public. No private, client or customer contracts were used at any stage.

## Why this exists

Most contract-clause datasets (CUAD, LEDGAR) are US filings with the SEC. Indian contracts read differently: arbitration under the Arbitration and Conciliation Act, 1996, courts at a named Indian city, stamp duty, GST, "Political" and "Non-Political" force majeure events, and long government concession templates. This project asks a simple question with an honest test: **how well does a clause classifier trained mostly on US contracts transfer to Indian ones, and how much does a small amount of Indian data and Indian legal pre-training help?**

## Results

The Indian test set is built from contract *families* (power purchase agreements, an O&M agreement, a highway consultancy agreement) that are completely absent from training. Test clauses that were near-duplicates of any training clause (TF-IDF cosine ≥ 0.85) were removed ({near_dup} removed). 95% confidence intervals are from 1,000 bootstrap resamples of the test set.

{table}

ECE is expected calibration error after temperature scaling (T = {temperature} for the final model), fitted on LEDGAR validation data only so the Indian test set is never touched.

### Final model, per clause type (Indian test set)

{per_class}

### Where it goes wrong

{confusions}

## Data

| Part | Source | Size |
|---|---|---|
| US provisions | LEDGAR via LexGLUE (CC BY 4.0), 30 of its 100 labels mapped onto ours, capped per label | {n_ledgar} clauses |
| Indian train | Clauses from NITI Aayog and Ministry of Shipping model concession / EPC agreements | {n_india_train} clauses |
| Indian test | Clauses from Ministry of Power, state DISCOM, state health department, World Bank India and NHIDCL agreements | {n_india_test} clauses |

Indian clauses are labelled **automatically from their own headings** (for example `29.1 Force Majeure`), falling back to the Article title (for example sub-clauses under `ARTICLE 39 DISPUTE RESOLUTION`). The heading and clause number are then removed from the text, so the model has to read the clause itself. Heading-based labels are noisy, so treat the Indian numbers as an estimate rather than a gold-standard benchmark.

`force_majeure` and `limitation_of_liability` do not exist in LEDGAR, so the model learns them from Indian data only. The `ledgar_only` rows show what happens without it.

Source documents:

{sources}

## Use

```python
from transformers import pipeline
clf = pipeline("text-classification", model="PATH_OR_REPO_ID", top_k=3)
clf("Any Dispute which is not resolved amicably by conciliation shall be finally decided by "
    "reference to arbitration by a Board of Arbitrators appointed under the Rules of Arbitration "
    "of the Indian Council of Arbitration.")
```

## Limits

- 14 types only, and there is no "other" class. Every input gets one of the 14 labels, so filter by confidence (the probabilities are calibrated) or segment documents first.
- Indian training data comes from government infrastructure templates. Private commercial contracts (SaaS, employment, NDAs) may look different, and performance there is not measured.
- Labels on Indian data are heading-derived and unreviewed; some test errors may be label errors.
- Input is truncated to 256 tokens.
- Not legal advice. A clause type is not a judgement about whether a clause is fair, enforceable or risky.

## Training

AdamW, learning rate 3e-5, batch 16, 2 epochs, linear warm-up 6%, max length 256, Indian training clauses repeated 3x to balance against LEDGAR, seed 13. Trained on an Apple-silicon laptop. Code, data-building scripts and all ablations: see the GitHub repository.

## Citation

Base model: Paul, Mandal, Goyal, Ghosh. *Pre-trained Language Models for the Legal Domain: A Case Study on Indian Law.* ICAIL 2023.
LEDGAR: Tuggener et al., LREC 2020. LexGLUE: Chalkidis et al., ACL 2022.
