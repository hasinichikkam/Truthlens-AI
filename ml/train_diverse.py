"""
train_diverse.py - Step 2: does adding WELFake make the model generalise better?

    python ml/train_diverse.py

It compares two models on the SAME held-out articles:
  Model A: trained on ISOT only
  Model B: trained on ISOT + half of WELFake
Model B is saved as ml/saved_model/baseline_diverse_pipeline.joblib.
Your current baseline_pipeline.joblib is NOT touched.
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from data_prep import load_dataset, prepare, clean_text, MIN_TEXT_CHARS
from train_baseline import build_pipeline, ROOT

LABELS = ["REAL", "FAKE"]


def dedupe_key(text):
    """Letters and digits of the first 300 characters: catches near-identical copies."""
    return re.sub(r"[^a-z0-9]", "", text.lower())[:300]


def load_welfake(path):
    """Read WELFake and clean it exactly like ISOT. Labels stay 0/1 for now."""
    if not path.exists():
        raise FileNotFoundError(f"WELFake file not found: {path}")
    df = pd.read_csv(path)
    for col in ("title", "text", "label"):
        if col not in df.columns:
            raise ValueError(f"Expected a '{col}' column but found: {list(df.columns)}")
    report = {"raw_rows": int(len(df)), "raw_label_counts": df["label"].value_counts().to_dict()}

    df["label_raw"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label_raw"].isin([0, 1])].copy()
    df["label_raw"] = df["label_raw"].astype(int)
    title = df["title"].fillna("").astype(str).map(clean_text)
    body = df["text"].fillna("").astype(str).map(clean_text)
    df["content"] = (title + ". " + body).str.strip(" .")

    short = df["content"].str.len() < MIN_TEXT_CHARS
    report["too_short_removed"] = int(short.sum())
    df = df[~short].copy()

    df["key"] = df["content"].map(dedupe_key)
    conflict = df.groupby("key")["label_raw"].transform("nunique") > 1
    report["conflicting_removed"] = int(conflict.sum())
    df = df[~conflict]
    before = len(df)
    df = df.drop_duplicates(subset="key")
    report["duplicates_removed"] = int(before - len(df))
    return df[["content", "key", "label_raw"]].reset_index(drop=True), report


def evaluate(model, x, y):
    pred = model.predict(x)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_fake": f1_score(y, pred, pos_label="FAKE"),
        "f1_macro": f1_score(y, pred, average="macro"),
        "confusion_matrix_rows_actual_REAL_FAKE": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "rows": int(len(y)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--isot-dir", default=str(ROOT / "ml" / "data" / "raw"))
    parser.add_argument("--welfake", default=str(ROOT / "ml" / "data" / "raw" / "WELFake_Dataset.csv"))
    parser.add_argument("--model-dir", default=str(ROOT / "ml" / "saved_model"))
    parser.add_argument("--fake-label", type=int, default=1, choices=[0, 1],
                        help="which WELFake label number means FAKE (default 1, checked automatically)")
    parser.add_argument("--welfake-test-size", type=float, default=0.5)
    parser.add_argument("--max-welfake", type=int, default=None, help="use fewer WELFake rows if memory is low")
    args = parser.parse_args()

    print("Step 1/6: loading and cleaning ISOT ...")
    isot, isot_report = prepare(load_dataset(args.isot_dir))
    print("  ISOT rows:", isot_report["final_rows"], isot_report["final_per_label"])
    x_tr, x_te, y_tr, y_te = train_test_split(isot["content"], isot["label"], test_size=0.2,
                                              stratify=isot["label"], random_state=42)

    print("\nStep 2/6: loading and cleaning WELFake ...")
    wel, wel_report = load_welfake(Path(args.welfake))
    for key, value in wel_report.items():
        print(f"  {key:22}: {value}")
    isot_keys = set(isot["content"].map(dedupe_key))
    overlap = wel["key"].isin(isot_keys)
    print(f"  overlap with ISOT, removed: {int(overlap.sum())}  (stops the test from reusing articles the model has seen)")
    wel = wel[~overlap].reset_index(drop=True)

    print("\nStep 3/6: training Model A (ISOT only) ...")
    model_a = build_pipeline().fit(x_tr, y_tr)

    # Which WELFake number means FAKE? Its documentation is ambiguous, so test it.
    sample = wel.sample(n=min(4000, len(wel)), random_state=0)
    guess = np.where(sample["label_raw"] == args.fake_label, "FAKE", "REAL")
    agree = float(np.mean(model_a.predict(sample["content"]) == guess))
    print(f"\n  Label check: with label {args.fake_label} = FAKE, the ISOT model agrees on {agree:.1%} of a WELFake sample.")
    if agree < 0.45:
        raise SystemExit(f"\nSTOP: agreement is below 45%, so label {args.fake_label} is probably REAL, not FAKE.\n"
                         f"Run again with:  python ml/train_diverse.py --fake-label {1 - args.fake_label}")
    if agree < 0.55:
        print("  WARNING: close to 50%, so this check cannot tell. Look at some articles by hand before trusting the labels.")
    wel["label"] = np.where(wel["label_raw"] == args.fake_label, "FAKE", "REAL")
    if args.max_welfake and len(wel) > args.max_welfake:
        wel = wel.sample(n=args.max_welfake, random_state=42).reset_index(drop=True)
    print("  WELFake rows used:", len(wel), wel["label"].value_counts().to_dict())

    wx_tr, wx_te, wy_tr, wy_te = train_test_split(wel["content"], wel["label"], test_size=args.welfake_test_size,
                                                  stratify=wel["label"], random_state=42)

    print("\nStep 4/6: training Model B (ISOT + WELFake train part) ... this can take several minutes")
    model_b = build_pipeline().fit(pd.concat([x_tr, wx_tr]), pd.concat([y_tr, wy_tr]))

    print("\nStep 5/6: evaluating both models on held-out articles ...")
    results = {
        "A_isot_only": {"isot_test": evaluate(model_a, x_te, y_te), "welfake_test": evaluate(model_a, wx_te, wy_te)},
        "B_isot_plus_welfake": {"isot_test": evaluate(model_b, x_te, y_te), "welfake_test": evaluate(model_b, wx_te, wy_te)},
    }
    print(f"\n{'Test set':<22}{'Model':<22}{'Accuracy':>10}{'F1 (FAKE)':>11}{'F1 macro':>10}")
    for test, name in (("isot_test", "ISOT held-out"), ("welfake_test", "WELFake held-out")):
        for model_key, model_name in (("A_isot_only", "A: ISOT only"), ("B_isot_plus_welfake", "B: ISOT + WELFake")):
            m = results[model_key][test]
            print(f"{name:<22}{model_name:<22}{m['accuracy']:>10.4f}{m['f1_fake']:>11.4f}{m['f1_macro']:>10.4f}")
    print("\nConfusion matrices on WELFake held-out (rows = actual, columns = predicted; order REAL, FAKE):")
    for model_key in results:
        print(model_key, results[model_key]["welfake_test"]["confusion_matrix_rows_actual_REAL_FAKE"])

    print("\nStep 6/6: saving ...")
    out = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_b, out / "baseline_diverse_pipeline.joblib", compress=3)
    results["sklearn_version"] = sklearn.__version__
    results["welfake_fake_label_used"] = args.fake_label
    (out / "diverse_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("  saved:", out / "baseline_diverse_pipeline.joblib")
    print("  saved:", out / "diverse_comparison.json")
    print("\nYour current baseline_pipeline.joblib was NOT changed.")


if __name__ == "__main__":
    main()