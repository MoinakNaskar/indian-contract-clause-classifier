# Indian contract clause classifier

Fine-tunes [InLegalBERT](https://huggingface.co/law-ai/InLegalBERT) to label a contract clause as one of 14 types (governing law, dispute resolution, indemnity, limitation of liability, force majeure, confidentiality, termination, assignment, IP, payment and taxes, notices, representations and warranties, insurance, boilerplate), and measures honestly how well it works on **Indian** contracts.

The question: clause datasets are almost all US SEC filings. How well does a classifier trained on them transfer to Indian contracts, and how much do a few hundred Indian clauses and Indian legal pre-training help?

- **Public data only.** LEDGAR (US provisions, CC BY 4.0) and clauses from public Indian government model contracts (NITI Aayog, Ministry of Power, Ministry of Shipping, NHIDCL, state agencies). No private or client contracts.
- **A test set that can't be gamed.** Indian test contracts come from contract families never seen in training (power purchase agreements, O&M, highway consultancy). Near-duplicate clauses across the split are removed, because Indian government templates reuse a lot of text.
- **Labels without hand annotation.** Indian clauses are labelled from their own headings or Article titles, and the heading is stripped so the model must read the clause.
- **Ablations.** TF-IDF baseline vs. transformer, with and without Indian training data, and (with `FULL=1`) InLegalBERT vs. bert-base vs. LEGAL-BERT.
- **Calibrated.** Temperature scaling fitted on LEDGAR validation only; ECE reported.

Results: see [RESULTS.md](RESULTS.md). Model card: `runs/inlegalbert_mix/model/README.md`.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # FULL=1 ./run_all.sh for the pre-training ablations
```

`data/` and `runs/` are git-ignored: the PDFs are fetched from the publishers and are not redistributed.

## Layout

```
src/taxonomy.py       labels, LEDGAR label mapping, heading rules
src/sources.py        Indian source documents and the train/test family split
src/india_segment.py  splits model-contract text into labelled clauses
src/build_data.py     builds all datasets, dedupes, removes near-duplicates
src/baseline.py       TF-IDF + logistic regression
src/train.py          fine-tuning, temperature scaling, evaluation with bootstrap CIs
src/make_card.py      RESULTS.md and the Hugging Face model card
```
