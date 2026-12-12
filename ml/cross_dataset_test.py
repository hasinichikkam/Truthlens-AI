"""
cross_dataset_test.py - Objective 4 of the project doc: test models trained on ISOT
on a DIFFERENT dataset (WELFake) to measure real-world generalisation.

    python ml/cross_dataset_test.py --flip-labels   # your copy of WELFake has 0/1 reversed
    python ml/cross_dataset_test.py                 # use this if the label check looks right
    python ml/cross_dataset_test.py --flip-labels --max-rows 20000   # faster, random subset

Expected CSV columns: title, text, label (WELFake_Dataset.csv has these).
Both models are tested on EXACTLY THE SAME articles, so their scores can be compared.
Nothing is trained or saved except small result JSON files.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from data_prep import MIN_TEXT_CHARS, clean_text, load_dataset, prepare

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["REAL", "FAKE"]
BATCH = 5000

MODELS = {   # name -> (file, deep_clean)
    "round1_clean": ("baseline_pipeline.joblib", False),
    "round2_deep": ("baseline_pipeline_deep.joblib", True),
}


def load_external(path, flip):
    df = pd.read_csv(path)
    for col in ("title", "text", "label"):
        if col not in df.columns:
            raise SystemExit(f"Expected a '{col}' column but found {list(df.columns)}")
    df = df.dropna(subset=["label"]).copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    # Kaggle description of WELFake: 0 = fake, 1 = real. Some copies are the reverse.
    real_value = 0 if flip else 1
    df["label"] = np.where(df["label"].astype(int) == real_value, "REAL", "FAKE")
    return df.reset_index(drop=True)


def label_check(df, n=3):
    print("\n=== LABEL CHECK: read these and confirm the labels make sense ===")
    for lab in ("REAL", "FAKE"):
        print(f"\n--- examples labelled {lab} ---")
        for _, r in df[df.label == lab].sample(n, random_state=1).iterrows():
            print(" *", (r.title or r.text)[:140].replace("\n", " "))
    print("\nIf 'REAL' examples look like conspiracy/sensational pieces, "
          "toggle --flip-labels.\n")


def build_content(df, deep):
    t = df["title"].map(lambda x: clean_text(x, True, deep))
    b = df["text"].map(lambda x: clean_text(x, True, deep))
    return (t + ". " + b).str.strip(" .")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "ml" / "data" / "raw" / "WELFake_Dataset.csv"))
    ap.add_argument("--model-dir", default=str(ROOT / "ml" / "saved_model"))
    ap.add_argument("--flip-labels", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0, help="optional: test on a random subset")
    args = ap.parse_args()

    ext = load_external(args.file, args.flip_labels)
    print(f"Loaded {len(ext)} rows from {Path(args.file).name} "
          f"({(ext.label == 'REAL').sum()} REAL, {(ext.label == 'FAKE').sum()} FAKE)")
    label_check(ext)

    # ---- ONE shared test set for every model --------------------------------
    # Articles that also exist in ISOT would make the test unfair, so they are removed.
    # The overlap check always uses the same (round-1) cleaning on both sides.
    isot, _ = prepare(load_dataset(ROOT / "ml" / "data" / "raw"), remove_source=True)
    isot_keys = set(isot["content"].str.lower().str[:200])

    key = build_content(ext, deep=False)
    keep = key.str.len() >= MIN_TEXT_CHARS
    keep &= ~key.duplicated()
    keep &= ~key.str.lower().str[:200].isin(isot_keys)
    test = ext[keep].copy()
    print(f"Shared test set: {len(test)} articles "
          f"({len(ext) - len(test)} removed: too short, duplicate, or also in ISOT)")
    if args.max_rows and len(test) > args.max_rows:
        test = test.sample(args.max_rows, random_state=42)
        print(f"Using a random subset of {len(test)} articles")
    print(f"Test set: {(test.label == 'REAL').sum()} REAL, {(test.label == 'FAKE').sum()} FAKE\n")

    model_dir = Path(args.model_dir)
    results = {}
    for name, (fname, deep) in MODELS.items():
        path = model_dir / fname
        if not path.exists():
            print(f"[skip] {name}: {path.name} not found")
            continue
        texts = build_content(test, deep).tolist()
        y = test["label"]

        model = joblib.load(path)
        # predict in batches of 5000 articles, one pass only (saves memory and time)
        probs = np.vstack([model.predict_proba(texts[i:i + BATCH])
                           for i in range(0, len(texts), BATCH)])
        pred = model.classes_[probs.argmax(axis=1)]
        proba = probs.max(axis=1)
        res = {
            "rows_tested": int(len(test)),
            "accuracy": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"),
            "precision_fake": precision_score(y, pred, pos_label="FAKE"),
            "recall_fake": recall_score(y, pred, pos_label="FAKE"),
            "recall_real": recall_score(y, pred, pos_label="REAL"),
            "confusion_matrix_rows_actual_REAL_FAKE": confusion_matrix(y, pred, labels=LABELS).tolist(),
            "mean_confidence": float(proba.mean()),
            "share_predicted_FAKE": float((pred == "FAKE").mean()),
            "share_actually_FAKE": float((y == "FAKE").mean()),
        }
        results[name] = res
        (model_dir / f"cross_dataset_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

        print(f"=== {name}  ({len(test)} articles tested) ===")
        print(f"  accuracy {res['accuracy']:.4f} | macro-F1 {res['f1_macro']:.4f} | "
              f"fake precision {res['precision_fake']:.4f} | fake recall {res['recall_fake']:.4f} | "
              f"real recall {res['recall_real']:.4f}")
        print(f"  confusion (rows actual REAL,FAKE): {res['confusion_matrix_rows_actual_REAL_FAKE']}")
        print(f"  mean confidence {res['mean_confidence']:.2%} | predicted FAKE {res['share_predicted_FAKE']:.1%} "
              f"vs actually FAKE {res['share_actually_FAKE']:.1%}")
        if res["accuracy"] < 0.5:
            print("  WARNING: below 50% - the labels are probably reversed. "
                  "Toggle --flip-labels and run again.")

    if not results:
        raise SystemExit("No models found. Train first: python ml/train_baseline.py [--deep]")
    print(f"\nResults saved in {model_dir} (cross_dataset_*.json)")


if __name__ == "__main__":
    main()