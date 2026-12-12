"""clean_tests.py - drop test rows that are exact or near-duplicates (cosine >= 0.9) of training rows."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

D = Path(__file__).resolve().parent / "colab_data"
TH = 0.9
train = pd.read_csv(D / "train.csv")


def key(t):
    return re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()


train_set = set(train["text"].map(key))
vec = TfidfVectorizer(max_features=100000, sublinear_tf=True, stop_words="english")
Xtr = vec.fit_transform(train["text"].astype(str))

for name in ("test_isot", "test_welfake"):
    df = pd.read_csv(D / f"{name}.csv")
    best = np.zeros(len(df))
    Xte = vec.transform(df["text"].astype(str))
    for i in range(0, len(df), 500):
        best[i:i + 500] = (Xte[i:i + 500] @ Xtr.T).max(axis=1).toarray().ravel()
    leaked = df["text"].map(key).isin(train_set).to_numpy() | (best >= TH)
    df.assign(leaked=leaked).to_csv(D / f"{name}_flagged.csv", index=False)
    print(f"{name}: {len(df)} rows, {int(leaked.sum())} flagged, {int((~leaked).sum())} clean")