"""
data_prep.py - load, label, clean and de-duplicate the ISOT Fake News dataset.

Run on its own to INSPECT the data (nothing is trained or saved):
    python ml/data_prep.py

Cleaning levels
  remove_source=False            raw text (leakage demo)
  remove_source=True             round 1: source tags, URLs, handles, image credits
  remove_source=True, deep_clean round 2: also dates, weekdays, web boilerplate;
                                 train_baseline.py --deep also drops EXTRA_STOPWORDS
"""
import re
from pathlib import Path

import pandas as pd

MIN_TEXT_CHARS = 50  # articles shorter than this (after cleaning) are dropped

# ---------------------------------------------------------------- round 1
# Patterns that reveal the SOURCE of an article, not whether it is true.
# ISOT real articles come mostly from Reuters, so a model can "cheat" on these.
_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z0-9 .,'/&()-]{0,60}?\(Reuters\)\s*[-–—:]*\s*")
_SOURCE_WORD = re.compile(r"\breuters\b", re.I)
_IMAGE_CREDIT = re.compile(r"\b(featured\s+image|image|photo|screenshot)\s+(via|by|credit)[^.\n]{0,80}", re.I)
_URL = re.compile(r"https?://\S+|www\.\S+")
_PIC_TWITTER = re.compile(r"pic\.twitter\.com/\S+")
_HANDLE = re.compile(r"@\w+")
_EMPTY_PARENS = re.compile(r"\(\s*\)")
_SPACES = re.compile(r"\s+")

# ---------------------------------------------------------------- round 2 (deep)
_MONTHS = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
           r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_WEEKDAYS = r"(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
# "Nov. 8", "November 8, 2016", "8 November 2016"
_DATE_MD = re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", re.I)
_DATE_DM = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?(?:,?\s+\d{{4}})?\b", re.I)
_DATE_NUM = re.compile(r"\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b")
_WEEKDAY = re.compile(rf"\b{_WEEKDAYS}\b\.?", re.I)
_MONTH_ABBR = re.compile(r"\b(?:jan|feb|aug|sept|oct|nov|dec)\b\.?", re.I)   # unambiguous abbreviations only
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
# website leftovers common in the fake class
_WEB_JUNK = re.compile(
    r"\b(?:getty\s+images?|featured\s+image|read\s+more|click\s+here|share\s+this|"
    r"watch\s+(?:the\s+)?(?:video|here|below)|\(?\s*video\s*\)?\s*:|\[\s*video\s*\]|"
    r"follow\s+us\s+on|sign\s+up\s+for|subscribe\s+to)\b[^.\n]{0,60}", re.I)

# Words dropped by the vectoriser in --deep mode (on top of English stop words).
# Time words, attribution boilerplate, web leftovers, and 2016-17 politician names:
# none of these describe HOW a story is written.
EXTRA_STOPWORDS = sorted(set("""
monday tuesday wednesday thursday friday saturday sunday
january february march april may june july august september october november december
jan feb mar apr jun jul aug sep sept oct nov dec
said says say told statement spokesman spokeswoman spokesperson
video watch read image images featured getty com twitter pic via
obama barack hillary clinton trump donald gop
""".split()))


def clean_text(text, remove_source=True, deep_clean=False):
    """Normalise whitespace; optionally strip source tags, URLs and @handles."""
    text = str(text)
    if remove_source:
        text = _DATELINE.sub("", text)
        text = _URL.sub(" ", text)
        text = _PIC_TWITTER.sub(" ", text)
        text = _HANDLE.sub(" ", text)
        text = _IMAGE_CREDIT.sub(" ", text)
        text = _SOURCE_WORD.sub(" ", text)
        text = _EMPTY_PARENS.sub(" ", text)
    if deep_clean:
        text = _WEB_JUNK.sub(" ", text)
        text = _DATE_MD.sub(" ", text)
        text = _DATE_DM.sub(" ", text)
        text = _DATE_NUM.sub(" ", text)
        text = _WEEKDAY.sub(" ", text)
        text = _MONTH_ABBR.sub(" ", text)
        text = _YEAR.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def load_dataset(data_dir):
    """Read True.csv and Fake.csv and attach the REAL / FAKE labels."""
    data_dir = Path(data_dir)
    true_path, fake_path = data_dir / "True.csv", data_dir / "Fake.csv"
    for path in (true_path, fake_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
    real = pd.read_csv(true_path)
    fake = pd.read_csv(fake_path)
    real["label"] = "REAL"
    fake["label"] = "FAKE"
    return pd.concat([real, fake], ignore_index=True)


def prepare(df, remove_source=True, deep_clean=False):
    """Return (clean_df, report). clean_df has columns: content, label."""
    for col in ("title", "text"):
        if col not in df.columns:
            raise ValueError(f"Expected a '{col}' column but found: {list(df.columns)}")

    report = {"raw_rows": int(len(df)), "raw_per_label": df["label"].value_counts().to_dict()}
    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    report["rows_with_empty_text"] = int((df["text"].str.strip() == "").sum())

    # Title + body together. 'subject' and 'date' are NOT used: they leak the label.
    # Clean title and body SEPARATELY: the "CITY (Reuters) -" tag sits at the start of the body.
    clean_title = df["title"].map(lambda t: clean_text(t, remove_source, deep_clean))
    clean_body = df["text"].map(lambda t: clean_text(t, remove_source, deep_clean))
    df["content"] = (clean_title + ". " + clean_body).str.strip(" .")

    short = df["content"].str.len() < MIN_TEXT_CHARS
    report["too_short_removed"] = int(short.sum())
    df = df[~short]

    # Same article under both labels = contradictory, remove every copy.
    conflict = df.groupby("content")["label"].transform("nunique") > 1
    report["conflicting_removed"] = int(conflict.sum())
    df = df[~conflict]

    before = len(df)
    df = df.drop_duplicates(subset="content")
    report["duplicates_removed"] = int(before - len(df))

    df = df[["content", "label"]].reset_index(drop=True)
    report["final_rows"] = int(len(df))
    report["final_per_label"] = df["label"].value_counts().to_dict()
    return df, report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    raw = load_dataset(root / "ml" / "data" / "raw")
    print("Columns:", list(raw.columns))
    print("Missing values per column:\n", raw.isna().sum(), "\n")
    data, rep = prepare(raw)
    for key, value in rep.items():
        print(f"{key:24}: {value}")
    print("\nOne cleaned REAL example:\n", data[data.label == "REAL"].content.iloc[0][:300])
    print("\nOne cleaned FAKE example:\n", data[data.label == "FAKE"].content.iloc[0][:300])