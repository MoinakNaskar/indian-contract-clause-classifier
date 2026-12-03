"""Load the saved model and classify three Indian-style clauses, printing the top 3 labels with calibrated
probabilities (logits divided by the temperature fitted on LEDGAR validation data).

  python scripts/smoke_test.py [model_dir]
"""
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

path = sys.argv[1] if len(sys.argv) > 1 else "runs/inlegalbert_mix/model"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
T = getattr(model.config, "calibration_temperature", 1.0)

EXAMPLES = {
    "arbitration": (
        "Any Dispute which is not resolved amicably by conciliation within thirty days shall be finally settled by "
        "arbitration in accordance with the Arbitration and Conciliation Act, 1996. The seat of arbitration shall be "
        "New Delhi and the proceedings shall be conducted in English."),
    "force majeure": (
        "Neither Party shall be in breach of its obligations to the extent that performance is prevented by an act of "
        "God, epidemic, flood, cyclone, earthquake, war, riot or a nationwide strike not caused by the Affected Party, "
        "provided that the Affected Party notifies the other Party within seven days of the occurrence."),
    "governing law": (
        "This Agreement shall be construed and interpreted in accordance with and governed by the laws of India, and "
        "the courts at Mumbai shall have exclusive jurisdiction over all matters arising out of or relating to this "
        "Agreement."),
}

print(f"model: {path}   calibration temperature T = {T:.3f}")
for name, text in EXAMPLES.items():
    with torch.no_grad():
        logits = model(**tok(text, truncation=True, max_length=256, return_tensors="pt")).logits[0]
    p = torch.softmax(logits / T, -1)
    top = torch.topk(p, 3)
    labels = ", ".join(f"{model.config.id2label[int(i)]} {float(v):.2f}" for v, i in zip(top.values, top.indices))
    print(f"{name:<14} -> {labels}")
