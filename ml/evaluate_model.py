"""
evaluate_model.py - full evaluation + error analysis for a saved model.

    python ml/evaluate_model.py
    python ml/evaluate_model.py --model ml/saved_model/baseline_isot_only_backup.joblib

It rebuilds the SAME held-out test articles that train_diverse.py used, so the
numbers are comparable. Nothing is trained or changed.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split

from data_prep import load_dataset, prepare
from train_baseline import ROOT
from train_diverse import load_welfake, dedupe_key

LABELS = ["REAL", "FAKE"]


def rebuild_test_sets(isot_dir, welfake_path, out_dir):
    """Recreate the ISOT and WELFake test sets, and PROVE they match the earlier run."""
    cmp_path = out_dir / "diverse_comparison.json"
    if not cmp_path.exists():
        raise SystemExit("diverse_comparison.json not found. Run  python ml/train_diverse.py  first.")
    saved = json.loads(cmp_path.read_text(encoding="utf-8"))
    fake_label = saved["welfake_fake_label_used"]

    isot, _ = prepare(load_dataset(isot_dir))
    _, x_te, _, y_te = train_test_split(isot["content"], isot["label"], test_size=0.2,
                                        stratify=isot["label"], random_state=42)
    wel, _ = load_welfake(welfake_path)
    wel = wel[~wel["key"].isin(set(isot["content"].map(dedupe_key)))].reset_index(drop=True)
    wel["label"] = np.where(wel["label_raw"] == fake_label, "FAKE", "REAL")

    target = saved["B_isot_plus_welfake"]["welfake_test"]
    model_b = joblib.load(out_dir / "baseline_diverse_pipeline.joblib")
    # The earlier run may have used --max-welfake, so try the possible sizes and check which one matches.
    for n in (None, 2 * target["rows"], 2 * target["rows"] - 1):
        if n is not None and n >= len(wel):
            continue
        pool = wel if n is None else wel.sample(n=n, random_state=42).reset_index(drop=True)
        _, wx_te, _, wy_te = train_test_split(pool["content"], pool["label"], test_size=0.5,
                                              stratify=pool["label"], random_state=42)
        if len(wy_te) != target["rows"]:
            continue
        cm = confusion_matrix(wy_te, model_b.predict(wx_te), labels=LABELS).tolist()
        if cm == target["confusion_matrix_rows_actual_REAL_FAKE"]:
            print(f"  Test sets rebuilt and verified against your earlier run (WELFake test rows: {len(wy_te)}).")
            return x_te, y_te, wx_te, wy_te
    raise SystemExit("Could not rebuild the same WELFake test set as the earlier run.\n"
                     "Run train_diverse.py again without changes, then try this script again.")


def calibration_table(conf, correct):
    """Does '80% confident' really mean right about 80% of the time?"""
    edges = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if not m.any():
            continue
        avg_conf, acc = float(conf[m].mean()), float(correct[m].mean())
        ece += float(m.mean()) * abs(acc - avg_conf)
        rows.append({"confidence_range": f"{lo:.0%}-{min(hi, 1.0):.0%}", "articles": int(m.sum()),
                     "avg_confidence": round(avg_conf, 4), "actual_accuracy": round(acc, 4)})
    return rows, round(ece, 4)


def length_table(texts, correct):
    """Are short texts harder?"""
    n_chars = texts.str.len()
    rows = []
    for name, m in (("under 500 chars", n_chars < 500),
                    ("500 to 1500 chars", (n_chars >= 500) & (n_chars <= 1500)),
                    ("over 1500 chars", n_chars > 1500)):
        if m.any():
            rows.append({"length": name, "articles": int(m.sum()), "error_rate": round(float(1 - correct[m].mean()), 4)})
    return rows


def evaluate_set(model, x, y, name):
    proba = model.predict_proba(x)
    classes = list(model.classes_)
    pred = np.array(classes)[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    correct = (pred == y.to_numpy())
    y_fake = (y.to_numpy() == "FAKE").astype(int)
    p_fake = proba[:, classes.index("FAKE")]
    cal_rows, ece = calibration_table(conf, correct)

    print(f"\n================ {name} ({len(y)} articles) ================")
    print(classification_report(y, pred, digits=4))
    cm = confusion_matrix(y, pred, labels=LABELS)
    print("Confusion matrix (rows = actual, columns = predicted; order REAL, FAKE):\n", cm)
    roc, pr = roc_auc_score(y_fake, p_fake), average_precision_score(y_fake, p_fake)
    print(f"ROC-AUC: {roc:.4f}   PR-AUC (FAKE): {pr:.4f}")
    print("\nCalibration (a well-calibrated model has avg_confidence close to actual_accuracy):")
    print(pd.DataFrame(cal_rows).to_string(index=False))
    print(f"Expected calibration error (lower is better): {ece}")
    length_rows = length_table(x.reset_index(drop=True), pd.Series(correct))
    print("\nError rate by text length:")
    print(pd.DataFrame(length_rows).to_string(index=False))

    frame = pd.DataFrame({"test_set": name, "actual": y.to_numpy(), "predicted": pred,
                          "confidence_pct": (conf * 100).round(1), "n_chars": x.str.len().to_numpy(),
                          "text_start": x.str.slice(0, 400).str.replace(r"\s+", " ", regex=True).to_numpy(),
                          "correct": correct})
    metrics = {"accuracy": float(accuracy_score(y, pred)), "roc_auc": float(roc), "pr_auc_fake": float(pr),
               "ece": ece, "confusion_matrix_rows_actual_REAL_FAKE": cm.tolist(),
               "calibration": cal_rows, "error_rate_by_length": length_rows}
    return frame, metrics


def pick_errors(frame, per_direction):
    """A fixed random sample of wrong answers in each direction."""
    parts = []
    for actual in LABELS:
        wrong = frame[(~frame["correct"]) & (frame["actual"] == actual)]
        parts.append(wrong.sample(n=min(per_direction, len(wrong)), random_state=1))
    return pd.concat(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "ml" / "saved_model" / "baseline_pipeline.joblib"))
    parser.add_argument("--isot-dir", default=str(ROOT / "ml" / "data" / "raw"))
    parser.add_argument("--welfake", default=str(ROOT / "ml" / "data" / "raw" / "WELFake_Dataset.csv"))
    parser.add_argument("--out-dir", default=str(ROOT / "ml" / "saved_model"))
    args = parser.parse_args()
    out_dir, model_path = Path(args.out_dir), Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    print("Step 1/3: rebuilding the held-out test articles ...")
    x_isot, y_isot, x_wel, y_wel = rebuild_test_sets(Path(args.isot_dir), Path(args.welfake), out_dir)
    model = joblib.load(model_path)
    print("  Model under test:", model_path.name)

    print("\nStep 2/3: evaluating ...")
    f_isot, m_isot = evaluate_set(model, x_isot, y_isot, "ISOT held-out")
    f_wel, m_wel = evaluate_set(model, x_wel, y_wel, "WELFake held-out")

    print("\nStep 3/3: saving ...")
    stem = model_path.stem
    (out_dir / f"evaluation_{stem}.json").write_text(
        json.dumps({"model": model_path.name, "isot_test": m_isot, "welfake_test": m_wel}, indent=2), encoding="utf-8")
    errors = pd.concat([pick_errors(f_wel, 20), pick_errors(f_isot, 5)]).drop(columns="correct")
    errors["reason"] = ""   # you fill this in
    errors.to_csv(out_dir / f"error_analysis_{stem}.csv", index=False, encoding="utf-8-sig")
    print("  saved:", out_dir / f"evaluation_{stem}.json")
    print(f"  saved: {out_dir / f'error_analysis_{stem}.csv'}  ({len(errors)} wrong answers for you to group by reason)")


if __name__ == "__main__":
    main()