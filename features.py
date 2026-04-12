"""
features.py — TF-IDF feature extraction for IMDB sentiment classification.

Implements the TF-IDF weighting scheme following Salton & Buckley [17],
Pang et al. [5], and the scikit-learn TfidfVectorizer [P6].

Mathematical formulation (from paper):

  TF(t, d)        = count of term t in document d
  TF_sublinear    = 1 + log(TF(t,d))  if TF > 0, else 0         [Eq. 6]
  IDF_smooth(t)   = log((1 + N) / (1 + df(t))) + 1               [Eq. 8]
  TF-IDF(t, d)    = TF_sublinear(t, d) * IDF_smooth(t)           [Eq. 9]
  TF-IDF_L2(t, d) = TF-IDF(t, d) / ||TF-IDF(d)||_2               [Eq. 10]

where N = number of documents, df(t) = number of documents containing t.

Key choices (justified by Pang et al. [5]):
  - sublinear_tf=True   : reduces dominance of high-frequency terms
  - use_idf=True        : IDF downweights uninformative terms [16]
  - norm='l2'           : L2 normalisation for SVM compatibility [7]
  - ngram_range=(1,2)   : unigrams + bigrams improve accuracy [5, 21]
  - max_features=100000 : optimal vocabulary size from ablation (Table 5)
  - analyzer='word'     : word-level tokenisation

Usage:
    from features import build_tfidf, transform

    vectorizer, X_train_tfidf = build_tfidf(X_train)
    X_test_tfidf = transform(vectorizer, X_test)

    # Or with custom settings:
    vectorizer, X_train_tfidf = build_tfidf(
        X_train,
        ngram_range=(1, 2),
        max_features=100_000,
        sublinear_tf=True,
    )
"""

import joblib
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


# Default hyperparameters matching the optimal configuration (Table 5, paper)
DEFAULT_TFIDF_PARAMS = {
    "ngram_range":  (1, 2),     # unigrams + bigrams [5, 21]
    "max_features": 100_000,    # optimal vocabulary size from ablation
    "sublinear_tf": True,       # 1 + log(TF) scaling [Eq. 6]
    "use_idf":      True,       # IDF weighting [Eq. 8]
    "norm":         "l2",       # L2 normalisation [Eq. 10]
    "analyzer":     "word",     # word-level n-grams
    "min_df":       2,          # ignore terms appearing in fewer than 2 docs
    "smooth_idf":   True,       # smoothed IDF to avoid zero-division [Eq. 8]
    "strip_accents": "unicode", # normalise accented characters
}


def build_tfidf(
    X_train: list[str],
    ngram_range: tuple = (1, 2),
    max_features: int = 100_000,
    sublinear_tf: bool = True,
    **kwargs,
) -> tuple:
    """
    Fit a TfidfVectorizer [P6] on training documents and transform them.

    The vectorizer is fit ONLY on training data to prevent information
    leakage from the test set into IDF statistics (Kohavi [24]).

    Parameters
    ----------
    X_train : list[str]
        Preprocessed training texts.
    ngram_range : tuple
        (min_n, max_n) for n-gram extraction. Default (1,2) = unigrams+bigrams.
    max_features : int
        Maximum vocabulary size (top features by corpus TF). Default 100,000.
    sublinear_tf : bool
        Apply sublinear TF scaling (1 + log(TF)). Default True.
    **kwargs : dict
        Additional keyword arguments passed to TfidfVectorizer.

    Returns
    -------
    vectorizer : TfidfVectorizer
        Fitted vectorizer. Use transform() to apply to test data.
    X_train_tfidf : scipy.sparse.csr_matrix
        TF-IDF feature matrix for training data, shape (n_train, max_features).
    """
    params = {**DEFAULT_TFIDF_PARAMS}
    params.update({
        "ngram_range":  ngram_range,
        "max_features": max_features,
        "sublinear_tf": sublinear_tf,
        **kwargs,
    })

    print(f"Fitting TF-IDF vectorizer...")
    print(f"  ngram_range  = {params['ngram_range']}")
    print(f"  max_features = {params['max_features']:,}")
    print(f"  sublinear_tf = {params['sublinear_tf']}")

    vectorizer = TfidfVectorizer(**params)
    X_train_tfidf = vectorizer.fit_transform(X_train)

    actual_vocab = X_train_tfidf.shape[1]
    print(f"Vocabulary size: {actual_vocab:,} terms")
    print(f"Train matrix shape: {X_train_tfidf.shape}")
    print(f"Matrix density: {X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.6f}\n")

    return vectorizer, X_train_tfidf


def transform(vectorizer: TfidfVectorizer, X: list[str]):
    """
    Apply a fitted TfidfVectorizer to new documents.

    Uses the vocabulary and IDF weights fitted on training data only.
    Out-of-vocabulary terms are silently ignored.

    Parameters
    ----------
    vectorizer : TfidfVectorizer
        A fitted vectorizer returned by build_tfidf().
    X : list[str]
        Preprocessed texts to transform.

    Returns
    -------
    scipy.sparse.csr_matrix
        TF-IDF feature matrix, shape (len(X), vocab_size).
    """
    X_tfidf = vectorizer.transform(X)
    print(f"Transformed {len(X)} documents -> shape {X_tfidf.shape}")
    return X_tfidf


def top_features_by_idf(vectorizer: TfidfVectorizer, n: int = 20) -> list[tuple]:
    """
    Return the n terms with the highest IDF scores (most discriminative).

    High IDF = rare across documents = potentially distinctive signal.
    """
    feature_names = vectorizer.get_feature_names_out()
    idf_scores    = vectorizer.idf_
    top_idx       = np.argsort(idf_scores)[-n:][::-1]
    return [(feature_names[i], round(idf_scores[i], 4)) for i in top_idx]


def save_vectorizer(vectorizer: TfidfVectorizer, path: str = "tfidf_vectorizer.joblib"):
    """Persist a fitted vectorizer to disk using joblib."""
    joblib.dump(vectorizer, path)
    print(f"Vectorizer saved to {path}")


def load_vectorizer(path: str = "tfidf_vectorizer.joblib") -> TfidfVectorizer:
    """Load a previously saved vectorizer."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    docs = [
        "this film was absolutely brilliant a masterpiece",
        "what a waste of time dreadful acting boring plot",
        "the cinematography is gorgeous but the story is awful",
        "best movie i have seen in years highly recommended",
        "i cannot believe how bad this was do not watch",
    ]
    vec, X = build_tfidf(docs, ngram_range=(1, 2), max_features=500)
    print(f"Shape: {X.shape}")
    print(f"Top IDF terms: {top_features_by_idf(vec, n=10)}")
