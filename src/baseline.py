"""TF-IDF + logistic regression baselines (both training mixes)."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from taxonomy import LABEL2ID, LABELS
from metrics import evaluate, load

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
ap.add_argument("--india_repeat", type=int, default=3); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
D = {k: load(f"{a.data}/{k}.jsonl") for k in ["ledgar_train", "ledgar_test", "india_train", "india_test"]}
res = {}
for mix in ["ledgar_only", "ledgar+india"]:
    tr = D["ledgar_train"] + (D["india_train"] * a.india_repeat if mix != "ledgar_only" else [])
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000),
                        LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))
    clf.fit([r["text"] for r in tr], [LABEL2ID[r["label"]] for r in tr])
    res[mix] = {}
    for ev in ["india_test", "ledgar_test"]:
        X, y = [r["text"] for r in D[ev]], [LABEL2ID[r["label"]] for r in D[ev]]
        P = np.zeros((len(X), len(LABELS))); P[:, clf.classes_] = clf.predict_proba(X)
        m = evaluate(y, P); res[mix][ev] = m
        print(f"tfidf-lr {mix:<14} {ev:<12} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} {m['macro_f1_95ci']}")
json.dump(res, open(f"{a.out}/baseline_tfidf.json", "w"), indent=1)
