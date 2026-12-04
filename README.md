# Indian contract clause classifier

Fine-tunes [InLegalBERT](https://huggingface.co/law-ai/InLegalBERT) to label a contract clause as one of 14 types (governing law, dispute resolution, indemnity, limitation of liability, force majeure, confidentiality, termination, assignment, IP, payment and taxes, notices, representations and warranties, insurance, boilerplate), and measures honestly how well it works on **Indian** contracts.

The question: clause datasets are almost all US SEC filings. How well does a classifier trained on them transfer to Indian contracts, and how much do a few hundred Indian clauses and Indian legal pre-training help?

- **Public data only.** LEDGAR (US provisions, CC BY 4.0) and clauses from public Indian government model contracts (NITI Aayog, Ministry of Shipping, Ministry of Road Transport & Highways, SECI, NHIDCL, SBM-Urban and state agencies). No private or client contracts.
- **A test set that can't be gamed.** Indian test contracts come from contract families never seen in training (power purchase agreements, O&M, highway consultancy, solid waste, water supply). Near-duplicate clauses are removed across the split and inside the test set, because Indian government templates reuse a lot of text.
- **Labels without hand annotation.** Indian clauses are labelled from their own headings or Article titles, and the heading is stripped so the model must read the clause.
- **Ablations.** TF-IDF baseline vs. transformer, each with and without Indian training data. `FULL=1` also compares InLegalBERT with bert-base and LEGAL-BERT; those runs have not been done yet.
- **Calibrated.** Temperature scaling fitted on LEDGAR validation only; ECE reported.

Results and findings: [RESULTS.md](RESULTS.md). Model card: [model_card/README.md](model_card/README.md).

- Model on Hugging Face: [Moinaknaskar/indian-contract-clause-classifier](https://huggingface.co/Moinaknaskar/indian-contract-clause-classifier)
- Try it in the browser: [demo Space](https://huggingface.co/spaces/Moinaknaskar/indian-contract-clause-classifier)
- Labels and source links for the Indian clauses: [Moinaknaskar/indian-contract-clauses](https://huggingface.co/datasets/Moinaknaskar/indian-contract-clauses) (metadata only; the clause text is not redistributed, a script rebuilds it from the publishers' PDFs)

In short: a model trained only on US contracts drops from macro-F1 0.97 on US clauses to about 0.68 on Indian ones; adding 515 Indian clauses lifts that to 0.78 (InLegalBERT) and 0.81 (TF-IDF baseline). On this small test set the fine-tuned model does not beat the TF-IDF baseline.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # FULL=1 ./run_all.sh for the pre-training ablations
python scripts/smoke_test.py   # load the saved model and classify three example clauses
```

Each fine-tune takes about 45 minutes on an Apple M2 laptop.

`data/` and `runs/` are git-ignored: the PDFs are fetched from the publishers and are not redistributed.

## Layout

```
src/taxonomy.py       labels, LEDGAR label mapping, heading rules
src/sources.py        Indian source documents and the train/test family split
src/india_segment.py  splits model-contract text into labelled clauses
src/build_data.py     builds all datasets, dedupes, removes near-duplicates
src/baseline.py       TF-IDF + logistic regression
src/train.py          fine-tuning, temperature scaling, evaluation with bootstrap CIs
src/make_card.py      RESULTS.md (with findings) and the Hugging Face model card
scripts/smoke_test.py loads the saved model and prints calibrated top-3 labels
results/              TF-IDF baseline metrics
model_card/           copy of the generated model card
```
