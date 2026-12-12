"""
train_baseline.py - train TF-IDF + Logistic Regression and save the pipeline.

    python ml/train_baseline.py              # normal run, saves the model
    python ml/train_baseline.py --no-clean   # comparison only, never overwrites the model
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_prep import load_dataset, prepare

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["REAL", "FAKE"]


def build_pipeline():
    """TF-IDF turns text into numbers; Logistic Regression learns from them."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                                  min_df=5, max_df=0.9, max_features=50000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, solver="liblinear")),
    ])


def show_top_words(pipeline, n=15):
    """Words the model trusts most for each class: a quick check for shortcuts."""
    vocab = np.array(pipeline.named_steps["tfidf"].get_feature_names_out())
    clf = pipeline.named_steps["clf"]
    coef = clf.coef_[0] if list(clf.classes_).index("REAL") == 1 else -clf.coef_[0]
    order = np.argsort(coef)
    print("\nTop words pushing towards REAL:", ", ".join(vocab[order[-n:][::-1]]))
    print("Top words pushing towards FAKE:", ", ".join(vocab[order[:n]]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "ml" / "data" / "raw"))
    parser.add_argument("--model-dir", default=str(ROOT / "ml" / "saved_model"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-clean", action="store_true",
                        help="keep source tags (leakage demo). Does not save the model.")
    args = parser.parse_args()
    clean = not args.no_clean

    print("Step 1/5: loading data ...")
    data, report = prepare(load_dataset(args.data_dir), remove_source=clean)
    for key, value in report.items():
        print(f"  {key:24}: {value}")

    print("\nStep 2/5: stratified split (duplicates already removed, so no article is in both sets) ...")
    x_train, x_test, y_train, y_test = train_test_split(
        data["content"], data["label"], test_size=args.test_size,
        stratify=data["label"], random_state=42)
    print(f"  train: {len(x_train)} rows | test: {len(x_test)} rows")

    print("\nStep 3/5: training (this can take a minute or two) ...")
    pipeline = build_pipeline().fit(x_train, y_train)

    print("\nStep 4/5: evaluating on the unseen test set ...")
    pred = pipeline.predict(x_test)
    metrics = {
        "source_tags_removed": clean,
        "accuracy": accuracy_score(y_test, pred),
        "precision_fake": precision_score(y_test, pred, pos_label="FAKE"),
        "recall_fake": recall_score(y_test, pred, pos_label="FAKE"),
        "f1_fake": f1_score(y_test, pred, pos_label="FAKE"),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "confusion_matrix_rows_actual_REAL_FAKE": confusion_matrix(y_test, pred, labels=LABELS).tolist(),
        "train_rows": int(len(x_train)), "test_rows": int(len(x_test)),
        "sklearn_version": sklearn.__version__,
    }
    print(classification_report(y_test, pred, digits=4))
    print("Confusion matrix (rows = actual, columns = predicted; order REAL, FAKE):")
    print(np.array(metrics["confusion_matrix_rows_actual_REAL_FAKE"]))
    show_top_words(pipeline)

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    name = "baseline_metrics.json" if clean else "baseline_metrics_no_cleaning.json"
    (model_dir / name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if not clean:
        print("\nComparison run finished. Model NOT saved (kept your cleaned model safe).")
        return

    print("\nStep 5/5: saving and re-loading the pipeline to prove it works ...")
    path = model_dir / "baseline_pipeline.joblib"
    joblib.dump(pipeline, path, compress=3)
    reloaded = joblib.load(path)
    sample = x_test.iloc[0]
    print("  saved to:", path)
    print("  re-load test -> label:", reloaded.predict([sample])[0],
          "| confidence: %.2f%%" % (100 * reloaded.predict_proba([sample])[0].max()),
          "| actual:", y_test.iloc[0])


if __name__ == "__main__":
    main()