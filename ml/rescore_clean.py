"""rescore_clean.py - score Model B (TF-IDF) on all rows vs only the non-leaked rows."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "saved_model" / "baseline_diverse_pipeline.joblib")

for name in ("test_isot", "test_welfake"):
    df = pd.read_csv(ROOT / "colab_data" / f"{name}_flagged.csv")
    clean = df[~df["leaked"]]
    for label, part in (("all rows", df), ("clean rows only", clean)):
        pred = (model.predict(part["text"].astype(str)) == "FAKE").astype(int)
        print(f"{name:13} {label:16} n={len(part):6}  "
              f"accuracy={accuracy_score(part['label'], pred):.4f}  "
              f"f1_fake={f1_score(part['label'], pred):.4f}")