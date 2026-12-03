"""Build the training / evaluation data.

  python src/build_data.py --out data

1. LEDGAR (LexGLUE, CC BY 4.0): US SEC-filed provisions, mapped onto our 14 labels, capped per label.
2. Public Indian government model contracts (sources.py): downloaded, text-extracted, split into
   clauses and labelled from headings. Split by *document family* so no template appears on both sides,
   then any test clause that is a near-duplicate (TF-IDF cosine >= 0.85) of a training clause is removed.
"""
import argparse, hashlib, io, json, os, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from taxonomy import LABELS, LEDGAR_MAP
from india_segment import segment
from sources import SOURCES


def ledgar(cap, seed):
    from datasets import load_dataset
    ds = load_dataset("coastalcph/lex_glue", "ledgar")
    names = ds["train"].features["label"].names
    unmapped = sorted(n for n in names if n not in LEDGAR_MAP)
    missing = sorted(k for k in LEDGAR_MAP if k not in names)
    print(f"LEDGAR: {len(names)} labels, {len(names)-len(unmapped)} mapped; mapping keys not in LEDGAR: {missing}")
    rng = random.Random(seed)
    out = {}
    for split in ["train", "validation", "test"]:
        rows = [{"text": r["text"], "label": LEDGAR_MAP[names[r["label"]]], "source": "ledgar",
                 "ledgar_label": names[r["label"]]} for r in ds[split] if names[r["label"]] in LEDGAR_MAP]
        rng.shuffle(rows)
        c, kept = Counter(), []
        lim = cap if split == "train" else cap // 4
        for r in rows:
            if c[r["label"]] < lim:
                c[r["label"]] += 1; kept.append(r)
        out[split] = kept
        print(f"  ledgar {split}: {len(kept)}  {dict(sorted(c.items()))}")
    return out


def fetch(url, cache):
    import requests
    p = cache / (hashlib.sha1(url.encode()).hexdigest()[:12] + ".pdf")
    if not p.exists():
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0 (research; clause-classifier)"})
            r.raise_for_status(); content = r.content
        except requests.exceptions.SSLError:
            # some government servers omit the intermediate certificate; macOS curl verifies via the
            # system keychain, which completes the chain (verification stays on)
            import subprocess
            content = subprocess.run(["/usr/bin/curl", "-sfL", "--max-time", "120", url],
                                     capture_output=True, check=True).stdout
        if not content[:5] == b"%PDF-":
            raise ValueError("not a PDF")
        p.write_bytes(content); time.sleep(1)
    return p


def pdf_text(path):
    import shutil, subprocess
    if shutil.which("pdftotext"):
        return subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
                              capture_output=True, text=True).stdout
    from pypdf import PdfReader
    return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)


def near_dup_filter(test, train, thr):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if not test or not train:
        return test, 0
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit([r["text"] for r in train + test])
    A, B = v.transform([r["text"] for r in test]), v.transform([r["text"] for r in train])
    best = cosine_similarity(A, B).max(axis=1)
    keep = [r for r, s in zip(test, best) if s < thr]
    return keep, len(test) - len(keep)


def near_dup_within(rows, thr):
    """Greedy: keep a clause only if it is not a near-duplicate of one already kept. Several test documents
    are re-issues of one template (e.g. SECI PPAs), and counting the same clause four times would
    inflate the test set without adding evidence."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if len(rows) < 2:
        return rows, 0
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform([r["text"] for r in rows])
    S = cosine_similarity(X)
    kept = []
    for i in range(len(rows)):
        if all(S[i, j] < thr for j in kept):
            kept.append(i)
    return [rows[i] for i in kept], len(rows) - len(kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data"); ap.add_argument("--cap", type=int, default=800)
    ap.add_argument("--seed", type=int, default=13); ap.add_argument("--dup", type=float, default=0.85)
    a = ap.parse_args()
    out = Path(a.out); (out / "pdf").mkdir(parents=True, exist_ok=True)

    led = ledgar(a.cap, a.seed)

    india, report = [], []
    for s in SOURCES:
        try:
            txt = pdf_text(fetch(s["url"], out / "pdf"))
            cl = segment(txt, s["id"])
            for c in cl:
                c.update(source="india", family=s["family"], split=s["split"], url=s["url"])
            india += cl
            report.append({**s, "chars": len(txt), "clauses": len(cl), "labels": dict(Counter(c["label"] for c in cl))})
            print(f"  {s['id']:<28} {len(txt):>8} chars  {len(cl):>4} clauses")
        except Exception as e:
            report.append({**s, "error": repr(e)}); print(f"  {s['id']:<28} FAILED {e!r}")

    # exact-text dedupe within India set (re-issued versions of the same template)
    seen, uniq = set(), []
    for c in india:
        k = re.sub(r"\W+", "", c["text"].lower())[:400]
        if k not in seen:
            seen.add(k); uniq.append(c)
    print(f"India clauses: {len(india)} -> {len(uniq)} after exact dedupe")
    itrain = [c for c in uniq if c["split"] == "train"]
    itest = [c for c in uniq if c["split"] == "test"]
    itest, nd = near_dup_filter(itest, itrain, a.dup)
    print(f"India test: removed {nd} near-duplicates of train clauses (cosine >= {a.dup})")
    itest, nd_in = near_dup_within(itest, a.dup)
    print(f"India test: removed {nd_in} near-duplicates within the test set (re-issued templates)")

    def dump(name, rows):
        with open(out / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {name}: {len(rows)}  {dict(sorted(Counter(r['label'] for r in rows).items()))}")
    dump("ledgar_train.jsonl", led["train"]); dump("ledgar_val.jsonl", led["validation"])
    dump("ledgar_test.jsonl", led["test"]); dump("india_train.jsonl", itrain); dump("india_test.jsonl", itest)
    json.dump({"sources": report, "near_dup_removed": nd, "near_dup_within_test_removed": nd_in}, open(out / "build_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
