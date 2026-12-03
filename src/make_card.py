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

os.makedirs("runs/inlegalbert_mix/model", exist_ok=True)
open("RESULTS.md", "w").write(f"# Results\n\n{table}\n\n## Final model, per clause type (Indian test set)\n\n{per_class}\n\n"
    f"## Most common confusions (true → predicted)\n\n" + "\n".join(f"- {a} → {b}: {n}" for (a, b), n in conf_pairs) + "\n")

card = open(os.path.join(os.path.dirname(__file__), "card_template.md")).read().format(
    table=table, per_class=per_class, sources=src_rows and "\n".join(src_rows),
    n_india_train=len(itr), n_india_test=len(it), n_ledgar=len(lt), near_dup=br["near_dup_removed"],
    labels=", ".join(f"`{l}`" for l in LABELS), temperature=f"{final['temperature']:.3f}",
    confusions="\n".join(f"- `{a}` predicted as `{b}`: {n} clauses" for (a, b), n in conf_pairs),
    final_f1=f(final["india_test"]["macro_f1"]), final_acc=f(final["india_test"]["accuracy"]))
open("runs/inlegalbert_mix/model/README.md", "w").write(card)
print(table); print(per_class)
