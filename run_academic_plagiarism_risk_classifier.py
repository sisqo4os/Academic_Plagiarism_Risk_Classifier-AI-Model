#!/usr/bin/env python3
# =========================================================
# Model  206: Academic Plagiarism Risk Classifier
# Domain : Education & HR
# File   : academic_plagiarism_risk_classifier.onnx
# Output : plagiarism_risk_score
# =========================================================
# Flags academic submissions with high plagiarism risk from five text and submission signals.
#
# Input features (shape [1, 5]):
#   [0] similarity_score               — Text similarity to source corpus 0–1
#   [1] submission_speed               — Submitted very quickly vs expected time 0–1
#   [2] style_inconsistency            — Writing style inconsistency 0–1
#   [3] citation_lack                  — Missing expected citations 0–1
#   [4] prior_offences                 — Prior academic misconduct 0 or 1
#
# Score < 0.5 → LIKELY ORIGINAL ✅
# Score ≥ 0.5 → PLAGIARISM RISK ⚠️
#
# Run : py run_academic_plagiarism_risk_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "academic_plagiarism_risk_classifier.onnx")

print(f"\nLoading academic_plagiarism_risk_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "PLAGIARISM RISK ⚠️" if score >= 0.5 else "LIKELY ORIGINAL ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Academic Plagiarism Risk Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Original well-cited", "values": [0.05, 0.3, 0.1, 0.0, 0.0], "expected": "LIKELY ORIGINAL"},
    {"label": "Copied submission", "values": [0.9, 0.9, 0.8, 0.9, 1.0], "expected": "PLAGIARISM RISK"},
    {"label": "Borderline paraphrased", "values": [0.5, 0.5, 0.5, 0.5, 0.0], "expected": "PLAGIARISM RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: similarity_score, submission_speed, style_inconsistency, citation_lack, prior_offences\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
