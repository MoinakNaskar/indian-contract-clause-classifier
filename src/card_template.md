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

**On the held-out Indian contracts it reaches macro-F1 {final_f1} and accuracy {final_acc}.** A TF-IDF + logistic regression baseline trained on the same data does about as well (see Results), so this model is not a clear improvement over a simple keyword model on this test set.

All training data is public. No private, client or customer contracts were used at any stage.

Code and full evaluation: [github.com/MoinakNaskar/indian-contract-clause-classifier](https://github.com/MoinakNaskar/indian-contract-clause-classifier)

Try it in the browser: [demo Space](https://huggingface.co/spaces/Moinaknaskar/indian-contract-clause-classifier). Labels and source links for the Indian clauses: [Moinaknaskar/indian-contract-clauses](https://huggingface.co/datasets/Moinaknaskar/indian-contract-clauses) (metadata only; the clause text is rebuilt from the publishers' PDFs).

## Why this exists

Most contract-clause datasets (CUAD, LEDGAR) are US filings with the SEC. Indian contracts read differently: arbitration under the Arbitration and Conciliation Act, 1996, courts at a named Indian city, stamp duty, GST, "Political" and "Non-Political" force majeure events, and long government concession templates. This project asks a simple question with an honest test: **how well does a clause classifier trained mostly on US contracts transfer to Indian ones, and how much does a small amount of Indian data and Indian legal pre-training help?**

## Key findings

{findings}

## Results

The Indian test set is built from contract *families* that are completely absent from training: power purchase agreements, a hospital O&M agreement, a highway consultancy agreement, a solid-waste concession and a water-supply concession. Test clauses that were near-duplicates of any training clause (TF-IDF cosine ≥ 0.85) were removed ({near_dup} removed), and so were near-duplicates inside the test set, because several test documents are re-issues of one template ({near_dup_within} removed). 95% confidence intervals are from 1,000 bootstrap resamples of the test set.

{table}

ECE is expected calibration error after temperature scaling (T = {temperature} for the final model), fitted on LEDGAR validation data only so the Indian test set is never touched. Macro-F1 averages over the clause types present in the Indian test set; `intellectual_property` has no Indian test clauses, so it is not measured there.

### Final model, per clause type (Indian test set)

{per_class}

### Where it goes wrong

{confusions}

## Data

| Part | Source | Size |
|---|---|---|
| US provisions | LEDGAR via LexGLUE (CC BY 4.0), 31 of its 100 labels mapped onto ours, capped at 800 per label | {n_ledgar} clauses |
| Indian train | NITI Aayog, Ministry of Shipping and Ministry of Road Transport & Highways model concession / EPC agreements | {n_india_train} clauses |
| Indian test | SECI standard PPAs, Goa and Maharashtra KUSUM-A PPAs, an Odisha health department O&M agreement, the SBM-Urban solid-waste concession, the Shimla water-supply concession and an NHIDCL consultancy agreement | {n_india_test} clauses |

Indian clauses are labelled **automatically from their own headings** (for example `29.1 Force Majeure`), falling back to the Article title (for example sub-clauses under `ARTICLE 39 DISPUTE RESOLUTION`). The heading and clause number are then removed from the text, so the model has to read the clause itself. Heading-based labels are noisy, so treat the Indian numbers as an estimate rather than a gold-standard benchmark.

`force_majeure` and `limitation_of_liability` do not exist in LEDGAR, so the model learns them from Indian data only. The `ledgar_only` rows show what happens without it.

Two planned test documents were dropped because they could not be downloaded: the Ministry of Power medium-term model PPA (its link now returns 404) and the World Bank-hosted India solar PPA (the site refuses scripted downloads).

Source documents (clause counts are before deduplication):

{sources}

## Use

```python
from transformers import pipeline
clf = pipeline("text-classification", model="Moinaknaskar/indian-contract-clause-classifier", top_k=3)
clf("Any Dispute which is not resolved amicably by conciliation shall be finally decided by "
    "reference to arbitration by a Board of Arbitrators appointed under the Rules of Arbitration "
    "of the Indian Council of Arbitration.")
```

### Calibrated probabilities

`pipeline` returns a plain softmax over the logits, which is not calibrated. The calibration temperature is stored in the config as `calibration_temperature`; divide the logits by it before the softmax:

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
path = "Moinaknaskar/indian-contract-clause-classifier"
tok = AutoTokenizer.from_pretrained(path); model = AutoModelForSequenceClassification.from_pretrained(path)
probs = torch.softmax(model(**tok(text, return_tensors="pt", truncation=True)).logits / model.config.calibration_temperature, -1)
```

The temperature was fitted on US (LEDGAR) data and only partly fixes calibration on Indian clauses (see Key findings).

## Limits

- 14 types only, and there is no "other" class. Every input gets one of the 14 labels, so filter by confidence (the probabilities are calibrated) or segment documents first.
- Indian training data comes from government infrastructure templates. Private commercial contracts (SaaS, employment, NDAs) may look different, and performance there is not measured.
- Labels on Indian data come from headings, not from a lawyer. Manual checks of 100 clauses put label noise at about 5%, and 6 of 20 test errors read by hand were label errors.
- `limitation_of_liability` and `intellectual_property` have very few Indian examples; do not rely on the model for them.
- One training run with one seed; the confidence intervals cover test-set sampling only, not training variance.
- Input is truncated to 256 tokens.
- Not legal advice. A clause type is not a judgement about whether a clause is fair, enforceable or risky.

## Training

AdamW, learning rate 3e-5, batch 16, 2 epochs, linear warm-up 6%, max length 256, Indian training clauses repeated 3x to balance against LEDGAR, seed 13. Each run took about 45 minutes on an Apple M2 laptop (PyTorch MPS). Code, data-building scripts and evaluation: https://github.com/MoinakNaskar/indian-contract-clause-classifier

## Citation

Base model: Paul, Mandal, Goyal, Ghosh. *Pre-trained Language Models for the Legal Domain: A Case Study on Indian Law.* ICAIL 2023.
LEDGAR: Tuggener et al., LREC 2020. LexGLUE: Chalkidis et al., ACL 2022.
