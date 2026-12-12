"""
export_for_colab.py - prepare the exact same train/test articles for DistilBERT training on Google Colab.

    python ml/export_for_colab.py

Creates ml/colab_data/colab_data.zip containing:
  train.csv          ISOT train + WELFake train (the same articles Model B learned from)
  test_isot.csv      the same held-out ISOT articles
  test_welfake.csv   the same held-out WELFake articles
Columns: text, label   (label 0 = REAL, 1 = FAKE)
Nothing is trained and no existing file is changed.
"""
import argparse
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from data_prep import load_dataset, prepare
from train_baseline import ROOT
from train_diverse import load_welfake, dedupe_key

LABELS = ["REAL", "FAKE"]
MAX_CHARS = 1500   # DistilBERT reads at most 256 tokens (about 1,200 characters), so the rest is never used


def rebuild_all_splits(isot_dir, welfake_path, out_dir):
    """Recreate every split from train_diverse.py and PROVE it matches that run."""
    cmp_path = out_dir / "diverse_comparison.json"
    if not cmp_path.exists():
        raise SystemExit("diverse_comparison.json not found. Run  python ml/train_diverse.py  first.")
    saved = json.loads(cmp_path.read_text(encoding="utf-8"))
    fake_label = saved["welfake_fake_label_used"]

    isot, _ = prepare(load_dataset(isot_dir))
    x_tr, x_te, y_tr, y_te = train_test_split(isot["content"], isot["label"], test_size=0.2,
                                              stratify=isot["label"], random_state=42)
    wel, _ = load_welfake(welfake_path)
    wel = wel[~wel["key"].isin(set(isot["content"].map(dedupe_key)))].reset_index(drop=True)
    wel["label"] = np.where(wel["label_raw"] == fake_label, "FAKE", "REAL")

    target = saved["B_isot_plus_welfake"]["welfake_test"]
    model_b = joblib.load(out_dir / "baseline_diverse_pipeline.joblib")
    for n in (None, 2 * target["rows"], 2 * target["rows"] - 1):
        if n is not None and n >= len(wel):
            continue
        pool = wel if n is None else wel.sample(n=n, random_state=42).reset_index(drop=True)
        wx_tr, wx_te, wy_tr, wy_te = train_test_split(pool["content"], pool["label"], test_size=0.5,
                                                      stratify=pool["label"], random_state=42)
        if len(wy_te) != target["rows"]:
            continue
        cm = confusion_matrix(wy_te, model_b.predict(wx_te), labels=LABELS).tolist()
        if cm == target["confusion_matrix_rows_actual_REAL_FAKE"]:
            print(f"  Splits rebuilt and verified against your earlier run (WELFake test rows: {len(wy_te)}).")
            return (x_tr, y_tr, x_te, y_te, wx_tr, wy_tr, wx_te, wy_te)
    raise SystemExit("Could not rebuild the same splits as the earlier run. Run train_diverse.py again, then retry.")


def to_frame(texts, labels):
    return pd.DataFrame({
        "text": texts.str.slice(0, MAX_CHARS).str.replace(r"\s+", " ", regex=True).to_numpy(),
        "label": (labels.to_numpy() == "FAKE").astype(int),
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--isot-dir", default=str(ROOT / "ml" / "data" / "raw"))
    parser.add_argument("--welfake", default=str(ROOT / "ml" / "data" / "raw" / "WELFake_Dataset.csv"))
    parser.add_argument("--out-dir", default=str(ROOT / "ml" / "saved_model"))
    parser.add_argument("--export-dir", default=str(ROOT / "ml" / "colab_data"))
    args = parser.parse_args()

    print("Step 1/2: rebuilding the splits ...")
    x_tr, y_tr, x_te, y_te, wx_tr, wy_tr, wx_te, wy_te = rebuild_all_splits(
        Path(args.isot_dir), Path(args.welfake), Path(args.out_dir))

    print("\nStep 2/2: writing files ...")
    export = Path(args.export_dir)
    export.mkdir(parents=True, exist_ok=True)
    train = pd.concat([to_frame(x_tr, y_tr), to_frame(wx_tr, wy_tr)]).sample(frac=1, random_state=42)
    files = {"train.csv": train, "test_isot.csv": to_frame(x_te, y_te), "test_welfake.csv": to_frame(wx_te, wy_te)}
    for name, frame in files.items():
        frame.to_csv(export / name, index=False, encoding="utf-8")
        print(f"  {name:18} {len(frame):>6} rows | label counts (0=REAL, 1=FAKE): {frame['label'].value_counts().sort_index().to_dict()}")
    zip_path = export / "colab_data.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(export / name, arcname=name)
    print(f"\nUpload this one file to Colab: {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()