# Results

## Findings

- **Models trained on US contracts transfer poorly to Indian ones.** Trained on LEDGAR only, InLegalBERT scores macro-F1 0.972 on US test clauses but 0.676 on Indian test clauses (TF-IDF: 0.962 vs 0.641). Part of this gap is built in: `force_majeure` and `limitation_of_liability` do not exist in LEDGAR, so a US-only model cannot get them right.
- **A few hundred Indian clauses close much of the gap.** Adding 515 Indian training clauses raises Indian macro-F1 by 0.107 for InLegalBERT and 0.169 for TF-IDF, and accuracy by 0.138 and 0.164. InLegalBERT's calibration error on Indian clauses falls from 0.201 to 0.111, and US performance does not suffer (LEDGAR macro-F1 0.972 → 0.969).
- **Fine-tuned InLegalBERT does not beat the TF-IDF baseline on Indian clauses.** With the same training data it scores macro-F1 0.782 (0.685–0.831) against 0.810 (0.695–0.853) for TF-IDF + logistic regression; the intervals overlap heavily. Indian government contracts reuse template wording, so word overlap is a strong signal, and with 195 test clauses (several types have fewer than 10) the test cannot separate the two. Whether Indian legal pre-training helps compared with bert-base or LEGAL-BERT was not tested.
- **Weak spots.** `limitation_of_liability` gets F1 0.000 (3 test clauses, no LEDGAR examples) and `notices` has precision 0.400. The most common mistake is an Event of Default clause predicted as force majeure (6 cases): these clauses open with "unless any such event occurs as a result of a Force Majeure Event", and they come from re-issued PPA templates whose variants differ enough to pass the near-duplicate filter, so one template mistake is counted several times.
- **Some errors are label errors.** Indian labels come from clause headings. Two manual checks of 50 clauses each, made after tightening the heading rules, put label noise at about 5% (a check before the fixes found about 16%). Reading 20 of the 31 test errors by hand: 10 were model errors, 6 were label errors (for example billing reconciliation labelled as dispute resolution because of a "Disputed Bill" heading), 2 had text from a neighbouring clause spilled in by PDF extraction, and 2 were genuinely ambiguous.
- **Calibration does not transfer either.** The temperature fitted on US validation data (T = 1.17) moves InLegalBERT's Indian calibration error only from 0.124 to 0.111, so its probabilities on Indian clauses are still somewhat over-confident.

## All runs

| Model | Training data | Indian test macro-F1 (95% CI) | Indian test accuracy | LEDGAR test macro-F1 | ECE on Indian test |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | ledgar_only | 0.641 (0.529–0.688) | 0.713 | 0.962 | 0.128 |
| TF-IDF + logistic regression | ledgar+india | 0.810 (0.695–0.853) | 0.877 | 0.961 | 0.099 |
| law-ai/InLegalBERT | ledgar_only | 0.676 (0.569–0.716) | 0.703 | 0.972 | 0.201 |
| law-ai/InLegalBERT | ledgar+india | 0.782 (0.685–0.831) | 0.841 | 0.969 | 0.111 |

## Final model, per clause type (Indian test set)

| Clause type | Precision | Recall | F1 | Test clauses |
|---|---|---|---|---|
| governing_law | 0.800 | 1.000 | 0.889 | 4 |
| dispute_resolution | 0.800 | 0.615 | 0.696 | 13 |
| indemnity | 0.875 | 0.700 | 0.778 | 10 |
| limitation_of_liability | 0.000 | 0.000 | 0.000 | 3 |
| force_majeure | 0.759 | 1.000 | 0.863 | 22 |
| confidentiality | 0.667 | 1.000 | 0.800 | 2 |
| termination | 0.865 | 0.744 | 0.800 | 43 |
| assignment | 0.818 | 1.000 | 0.900 | 9 |
| payment_and_taxes | 0.897 | 0.852 | 0.874 | 61 |
| notices | 0.400 | 1.000 | 0.571 | 4 |
| representations_warranties | 1.000 | 1.000 | 1.000 | 5 |
| insurance | 1.000 | 1.000 | 1.000 | 13 |
| boilerplate | 1.000 | 1.000 | 1.000 | 6 |

## Most common confusions (true → predicted)

- termination → force_majeure: 6
- payment_and_taxes → termination: 5
- termination → notices: 4
- dispute_resolution → payment_and_taxes: 3
- indemnity → notices: 2
- limitation_of_liability → payment_and_taxes: 2
