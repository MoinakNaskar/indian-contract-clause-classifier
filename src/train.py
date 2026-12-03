"""Fine-tune an encoder for clause classification and evaluate on held-out Indian contracts.

  python src/train.py --model law-ai/InLegalBERT --mix ledgar+india --out runs/inlegalbert_mix
"""
import argparse, json, math, os, random, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from taxonomy import LABELS, LABEL2ID
from metrics import evaluate, load

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="law-ai/InLegalBERT"); ap.add_argument("--mix", default="ledgar+india",
                choices=["ledgar_only", "ledgar+india"])
ap.add_argument("--data", default="data"); ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--india_repeat", type=int, default=3); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--save", action="store_true")
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)

D = {k: load(f"{a.data}/{k}.jsonl") for k in ["ledgar_train", "ledgar_val", "ledgar_test", "india_train", "india_test"]}
train = D["ledgar_train"] + (D["india_train"] * a.india_repeat if a.mix == "ledgar+india" else [])
random.shuffle(train)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL2ID, ignore_mismatched_sizes=True).to(dev)


def collate(rows):
    enc = tok([r["text"] for r in rows], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor([LABEL2ID[r["label"]] for r in rows])
    return enc


dl = DataLoader(train, batch_size=a.bs, shuffle=True, collate_fn=collate)
steps = a.max_steps or math.ceil(len(dl) * a.epochs)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)


@torch.no_grad()
def logits_for(rows, bs=64):
    model.eval(); out = []
    for i in range(0, len(rows), bs):
        enc = collate(rows[i:i + bs]); enc.pop("labels")
        out.append(model(**{k: v.to(dev) for k, v in enc.items()}).logits.float().cpu())
    model.train(); return torch.cat(out) if out else torch.zeros(0, len(LABELS))


print(f"device={dev} train={len(train)} steps={steps}", flush=True)
step, t0 = 0, time.time(); model.train()
while step < steps:
    for b in dl:
        loss = model(**{k: v.to(dev) for k, v in b.items()}).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(); step += 1
        if step % 50 == 0:
            print(f"step {step}/{steps} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
        if step >= steps:
            break

# temperature scaling on LEDGAR validation (calibration without touching Indian test data)
yv = torch.tensor([LABEL2ID[r["label"]] for r in D["ledgar_val"]]); lv = logits_for(D["ledgar_val"])
logT = torch.zeros(1, requires_grad=True); o = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
def clo():
    o.zero_grad(); l = torch.nn.functional.cross_entropy(lv / logT.exp(), yv); l.backward(); return l
o.step(clo); T = float(logT.exp())

res = {"args": vars(a), "device": dev, "train_size": len(train), "temperature": T, "train_seconds": time.time() - t0}
for ev in ["india_test", "ledgar_test"]:
    rows = D[ev]; y = [LABEL2ID[r["label"]] for r in rows]; lg = logits_for(rows)
    m = evaluate(y, torch.softmax(lg / T, -1).numpy())
    m["ece_uncalibrated"] = evaluate(y, torch.softmax(lg, -1).numpy())["ece"]
    res[ev] = m
    print(f"{a.model} {a.mix} {ev}: acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} {m['macro_f1_95ci']} ece={m['ece']:.3f}")
    if ev == "india_test":
        P = torch.softmax(lg / T, -1)
        with open(f"{a.out}/india_test_predictions.jsonl", "w") as f:
            for r, p in zip(rows, P):
                f.write(json.dumps({"doc_id": r["doc_id"], "heading": r["heading"], "label": r["label"],
                                    "pred": LABELS[int(p.argmax())], "conf": float(p.max()),
                                    "text": r["text"][:400]}, ensure_ascii=False) + "\n")
json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
if a.save:
    model.config.calibration_temperature = T
    model.save_pretrained(f"{a.out}/model"); tok.save_pretrained(f"{a.out}/model")
