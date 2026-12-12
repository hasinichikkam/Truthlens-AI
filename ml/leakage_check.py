"""leakage_check.py - exact and near-duplicate check between train and test, plus a source-shortcut check."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

D = Path(__file__).resolve().parent / "colab_data"
train = pd.read_csv(D / "train.csv")
tests = {"ISOT test": pd.read_csv(D / "test_isot.csv"),
         "WELFake test": pd.read_csv(D / "test_welfake.csv")}


def key(t):
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


print("train label counts (0=REAL, 1=FAKE):", train["label"].value_counts().sort_index().to_dict())
train_keys = train["text"].map(key)
print("duplicates inside train:", int(train_keys.duplicated().sum()))
train_set = set(train_keys)

vec = TfidfVectorizer(max_features=100000, sublinear_tf=True, stop_words="english")
Xtr = vec.fit_transform(train["text"].astype(str))

for name, df in tests.items():
    keys = df["text"].map(key)
    print(f"\n{name}: {len(df)} rows")
    print("  duplicates inside test:", int(keys.duplicated().sum()))
    print("  exact matches in train:", int(keys.isin(train_set).sum()))
    Xte = vec.transform(df["text"].astype(str))
    best = np.zeros(len(df))
    for i in range(0, len(df), 500):
        best[i:i + 500] = (Xte[i:i + 500] @ Xtr.T).max(axis=1).toarray().ravel()
    for th in (0.95, 0.9, 0.8):
        print(f"  near-duplicates (cosine >= {th}):", int((best >= th).sum()))

print("\nSource shortcut check (share of training articles mentioning 'Reuters'):")
for lab, nm in ((0, "REAL"), (1, "FAKE")):
    share = train[train["label"] == lab]["text"].astype(str).str.contains("reuters", case=False).mean()
    print(f"  {nm}: {share:.1%}")