"""Collect results into RESULTS.md and write the Hugging Face model card (README.md) for the final model."""
import json, os, sys, glob
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
from taxonomy import LABELS
from metrics import load

R = []
b = json.load(open("results/baseline_tfidf.json"))
for mix, v in b.items():
    R.append(("TF-IDF + logistic regression", mix, v))
for p in sorted(glob.glob("runs/*/metrics.json")):
    m = json.load(open(p)); R.append((m["args"]["model"], m["args"]["mix"], m))

def f(x): return f"{x:.3f}"
rows = ["| Model | Training data | Indian test macro-F1 (95% CI) | Indian test accuracy | LEDGAR test macro-F1 | ECE on Indian test |",
        "|---|---|---|---|---|---|"]
for name, mix, m in R:
    it, lt = m["india_test"], m["ledgar_test"]
    ci = it["macro_f1_95ci"]
    rows.append(f"| {name} | {mix} | {f(it['macro_f1'])} ({f(ci[0])}–{f(ci[1])}) | {f(it['accuracy'])} | {f(lt['macro_f1'])} | {f(it['ece'])} |")
table = "\n".join(rows)

final = json.load(open("runs/inlegalbert_mix/metrics.json"))
pc = final["india_test"]["per_class"]
pcr = ["| Clause type | Precision | Recall | F1 | Test clauses |", "|---|---|---|---|---|"]
for l in LABELS:
    if l in pc:
        x = pc[l]; pcr.append(f"| {l} | {f(x['precision'])} | {f(x['recall'])} | {f(x['f1-score'])} | {int(x['support'])} |")
per_class = "\n".join(pcr)

it, itr = load("data/india_test.jsonl"), load("data/india_train.jsonl")
lt = load("data/ledgar_train.jsonl")
br = json.load(open("data/build_report.json"))
src_rows = ["| Document | Split | Clauses |", "|---|---|---|"] + [
    f"| [{s['id']}]({s['url']}) | {s['split']} | {s.get('clauses', 'failed')} |" for s in br["sources"]]
errs = [json.loads(l) for l in open("runs/inlegalbert_mix/india_test_predictions.jsonl")]
wrong = [e for e in errs if e["pred"] != e["label"]]
conf_pairs = Counter((e["label"], e["pred"]) for e in wrong).most_common(6)


# ---- Findings (numbers are read from the result files; the error-review bullet is from reading 20 test errors by hand) ----
def get(name, mix):
    return next(m for n, x, m in R if n == name and x == mix)
tl, tm = get("TF-IDF + logistic regression", "ledgar_only"), get("TF-IDF + logistic regression", "ledgar+india")
il, im = get("law-ai/InLegalBERT", "ledgar_only"), get("law-ai/InLegalBERT", "ledgar+india")
def ci(m): c = m["india_test"]["macro_f1_95ci"]; return f"{f(c[0])}–{f(c[1])}"
pcf = final["india_test"]["per_class"]
fp = Counter((e["label"], e["pred"]) for e in wrong)
findings = "\n".join([
    f"- **Models trained on US contracts transfer poorly to Indian ones.** Trained on LEDGAR only, InLegalBERT scores "
    f"macro-F1 {f(il['ledgar_test']['macro_f1'])} on US test clauses but {f(il['india_test']['macro_f1'])} on Indian test clauses "
    f"(TF-IDF: {f(tl['ledgar_test']['macro_f1'])} vs {f(tl['india_test']['macro_f1'])}). Part of this gap is built in: "
    f"`force_majeure` and `limitation_of_liability` do not exist in LEDGAR, so a US-only model cannot get them right.",
    f"- **A few hundred Indian clauses close much of the gap.** Adding {len(itr)} Indian training clauses raises Indian macro-F1 "
    f"by {f(im['india_test']['macro_f1'] - il['india_test']['macro_f1'])} for InLegalBERT and "
    f"{f(tm['india_test']['macro_f1'] - tl['india_test']['macro_f1'])} for TF-IDF, and accuracy by "
    f"{f(im['india_test']['accuracy'] - il['india_test']['accuracy'])} and {f(tm['india_test']['accuracy'] - tl['india_test']['accuracy'])}. "
    f"InLegalBERT's calibration error on Indian clauses falls from {f(il['india_test']['ece'])} to {f(im['india_test']['ece'])}, "
    f"and US performance does not suffer (LEDGAR macro-F1 {f(il['ledgar_test']['macro_f1'])} → {f(im['ledgar_test']['macro_f1'])}).",
    f"- **Fine-tuned InLegalBERT does not beat the TF-IDF baseline on Indian clauses.** With the same training data it scores "
    f"macro-F1 {f(im['india_test']['macro_f1'])} ({ci(im)}) against {f(tm['india_test']['macro_f1'])} ({ci(tm)}) for TF-IDF + logistic "
    f"regression; the intervals overlap heavily. Indian government contracts reuse template wording, so word overlap is a strong signal, "
    f"and with {len(it)} test clauses (several types have fewer than 10) the test cannot separate the two. "
    f"Whether Indian legal pre-training helps compared with bert-base or LEGAL-BERT was not tested.",
    f"- **Weak spots.** `limitation_of_liability` gets F1 {f(pcf['limitation_of_liability']['f1-score'])} "
    f"({int(pcf['limitation_of_liability']['support'])} test clauses, no LEDGAR examples) and `notices` has precision "
    f"{f(pcf['notices']['precision'])}. The most common mistake is an Event of Default clause predicted as force majeure "
    f"({fp[('termination', 'force_majeure')]} cases): these clauses open with \"unless any such event occurs as a result of a Force "
    f"Majeure Event\", and they come from re-issued PPA templates whose variants differ enough to pass the near-duplicate filter, so one "
    f"template mistake is counted several times.",
    f"- **Some errors are label errors.** Indian labels come from clause headings. Two manual checks of 50 clauses each, made after "
    f"tightening the heading rules, put label noise at about 5% (a check before the fixes found about 16%). Reading 20 of the {len(wrong)} test errors by hand: 10 were model errors, 6 were label "
    f"errors (for example billing reconciliation labelled as dispute resolution because of a \"Disputed Bill\" heading), 2 had text from a "
    f"neighbouring clause spilled in by PDF extraction, and 2 were genuinely ambiguous.",
    f"- **Calibration does not transfer either.** The temperature fitted on US validation data (T = {final['temperature']:.2f}) "
    f"moves InLegalBERT's Indian calibration error only from {f(im['india_test']['ece_uncalibrated'])} to {f(im['india_test']['ece'])}, "
    f"so its probabilities on Indian clauses are still somewhat over-confident.",
])

os.makedirs("runs/inlegalbert_mix/model", exist_ok=True)
open("RESULTS.md", "w").write(f"# Results\n\n## Findings\n\n{findings}\n\n## All runs\n\n{table}\n\n## Final model, per clause type (Indian test set)\n\n{per_class}\n\n"
    f"## Most common confusions (true → predicted)\n\n" + "\n".join(f"- {a} → {b}: {n}" for (a, b), n in conf_pairs) + "\n")

card = open(os.path.join(os.path.dirname(__file__), "card_template.md")).read().format(
    table=table, per_class=per_class, sources=src_rows and "\n".join(src_rows),
    n_india_train=len(itr), n_india_test=len(it), n_ledgar=len(lt), near_dup=br["near_dup_removed"], near_dup_within=br.get("near_dup_within_test_removed", 0), findings=findings,
    labels=", ".join(f"`{l}`" for l in LABELS), temperature=f"{final['temperature']:.3f}",
    confusions="\n".join(f"- `{a}` predicted as `{b}`: {n} clauses" for (a, b), n in conf_pairs),
    final_f1=f(final["india_test"]["macro_f1"]), final_acc=f(final["india_test"]["accuracy"]))
open("runs/inlegalbert_mix/model/README.md", "w").write(card)
print(table); print(per_class)
