#!/usr/bin/env bash
# Full pipeline: data -> baselines -> fine-tunes (with ablations) -> results + model card.
# FULL=1 also runs the pre-training ablations (bert-base-uncased, legal-bert) — adds ~2 runs.
set -euo pipefail
python src/build_data.py --out data
python src/baseline.py --data data --out results
python src/train.py --model law-ai/InLegalBERT --mix ledgar_only  --out runs/inlegalbert_ledgar_only
python src/train.py --model law-ai/InLegalBERT --mix ledgar+india --out runs/inlegalbert_mix --save
if [[ "${FULL:-0}" == "1" ]]; then
  python src/train.py --model bert-base-uncased               --mix ledgar+india --out runs/bert_base_mix
  python src/train.py --model nlpaueb/legal-bert-base-uncased --mix ledgar+india --out runs/legalbert_mix
fi
python src/make_card.py
