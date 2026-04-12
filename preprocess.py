"""
preprocess.py — Data loading and text preprocessing for IMDB 50K sentiment classification.

Pipeline (following Pang et al. [5] and Maas et al. [P5]):
  1. Load CSV with pandas [P1]
  2. Strip HTML tags (regex [P3])
  3. Case-fold to lowercase
  4. Remove non-alphabetic characters
  5. Tokenize using NLTK [P2]
  6. Stopwords are RETAINED (Pang et al. [5] showed removal degrades SVM by 0.4%)
  7. No stemming (negligible impact per Pang et al. [5], omitted per Maas et al. [P5])

Dataset:
  IMDB Large Movie Review Dataset — Maas et al. [P5]
  50,000 reviews: 25,000 train, 25,000 test, balanced 50/50 pos/neg
  Download: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
  CSV columns: review (str), sentiment ('positive'/'negative')

Usage:
    from preprocess import load_imdb, preprocess_text

    X_train, X_test, y_train, y_test = load_imdb("IMDB Dataset.csv")
    clean = preprocess_text("This film was <b>amazing</b>!")
    # -> "this film was amazing"
"""

import re
import string
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize

# Download required NLTK data on first run
for resource in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_HTML_TAG   = re.compile(r"<[^>]+>")          # <br />, <b>, </p>, etc.
_URL        = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA  = re.compile(r"[^a-z\s]")         # keep only lowercase letters + spaces


def preprocess_text(text: str) -> str:
    """
    Clean a single review string.

    Steps
    -----
    1. Strip HTML tags          — IMDB reviews contain <br /> artifacts
    2. Lowercase                — case normalisation (Eq. 4 in paper)
    3. Remove URLs
    4. Remove non-alphabetic    — punctuation, digits, special chars
    5. Collapse whitespace

    Stopwords are NOT removed (Pang et al. [5]: removal degrades SVM by 0.4%).
    Stemming is NOT applied (Pang et al. [5], Maas et al. [P5]: negligible impact).
    """
    text = _HTML_TAG.sub(" ", text)    # Step 1: strip HTML
    text = text.lower()                # Step 2: lowercase
    text = _URL.sub(" ", text)         # Step 3: remove URLs
    text = _NON_ALPHA.sub(" ", text)   # Step 4: remove non-alpha
    text = re.sub(r"\s+", " ", text)   # Step 5: collapse whitespace
    return text.strip()


def tokenize(text: str) -> list[str]:
    """
    Tokenize a preprocessed text string using NLTK word_tokenize [P2].
    Returns a list of lowercase token strings.
    """
    return word_tokenize(text)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_imdb(csv_path: str) -> tuple:
    """
    Load the IMDB 50K CSV dataset [P5] and return train/test splits.

    The dataset is pre-split by Maas et al. [P5] to prevent reviewer
    overlap between train and test sets (no data leakage). The first
    25,000 rows are used as training, the last 25,000 as test, matching
    the official split designation.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file (columns: review, sentiment).

    Returns
    -------
    X_train, X_test : list[str]
        Preprocessed review texts.
    y_train, y_test : list[int]
        Binary labels: 1 = positive, 0 = negative.
    """
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Validate expected columns
    if "review" not in df.columns or "sentiment" not in df.columns:
        raise ValueError(
            "CSV must have 'review' and 'sentiment' columns. "
            f"Found: {list(df.columns)}"
        )

    print(f"Total rows: {len(df)}")
    print(f"Label distribution:\n{df['sentiment'].value_counts().to_string()}\n")

    # Map string labels to binary integers
    label_map = {"positive": 1, "negative": 0}
    df["label"] = df["sentiment"].map(label_map)

    if df["label"].isna().any():
        raise ValueError(
            f"Unexpected sentiment values: {df['sentiment'].unique()}"
        )

    # Preprocess all texts
    print("Preprocessing texts...")
    df["clean"] = df["review"].apply(preprocess_text)

    # Official train/test split: first 25K train, last 25K test
    train = df.iloc[:25000]
    test  = df.iloc[25000:]

    X_train = train["clean"].tolist()
    X_test  = test["clean"].tolist()
    y_train = train["label"].tolist()
    y_test  = test["label"].tolist()

    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Train pos: {sum(y_train)} | Train neg: {len(y_train) - sum(y_train)}")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        "This film was <b>absolutely brilliant</b>! A masterpiece.",
        "What a waste of time. Dreadful acting, boring plot.",
        "The cinematography is genuinely gorgeous, which makes it all the more "
        "painful that absolutely nothing else works in this film.",
    ]
    for s in samples:
        print(f"Raw:   {s[:70]}")
        print(f"Clean: {preprocess_text(s)}\n")
