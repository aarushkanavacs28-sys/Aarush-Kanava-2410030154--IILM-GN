# TF-IDF SVM Sentiment Classification — IMDB 50K

Complete implementation of the paper:

> **"Sentiment Classification of Movie Reviews Using TF-IDF Feature Extraction and Support Vector Machines on the IMDB 50K Dataset"**
> KES 2025

---

## Project structure

```
svm_tfidf_imdb/
├── preprocess.py    — HTML stripping, case folding, tokenisation (Pang et al. [5])
├── features.py      — TF-IDF vectorisation with sublinear scaling (Salton & Buckley [17])
├── classifier.py    — SVM training + grid search with stratified 5-fold CV (Kohavi [24])
├── evaluate.py      — All 5 metrics, confusion matrix, feature plots (Sokolova & Lapalme [27])
├── main.py          — End-to-end pipeline runner (CLI)
└── requirements.txt
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data (done automatically on first run, or manually):
python -c "import nltk; nltk.download('punkt')"
```

---

## Dataset

Download the **IMDB Dataset of 50K Movie Reviews** from Kaggle:

```
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
```

The CSV file has two columns: `review` (text) and `sentiment` (`positive`/`negative`).

---

## Running the pipeline

```bash
# Quick run — uses optimal hyperparameters from the paper (no grid search):
python main.py --csv "IMDB Dataset.csv"

# Full run with hyperparameter grid search (~48 min on CPU):
python main.py --csv "IMDB Dataset.csv" --grid-search

# Evaluate a previously saved model (skip retraining):
python main.py --csv "IMDB Dataset.csv" --load-model outputs/svm_model.joblib
```

All outputs are saved to `outputs/` by default:
- `tfidf_vectorizer.joblib` — fitted TF-IDF vectorizer
- `svm_model.joblib` — trained SVM classifier
- `confusion_matrix.png` — confusion matrix heatmap
- `top_features.png` — top 20 positive/negative SVM weight features
- `comparison_baselines.csv` — Table 6: comparison with published baselines
- `per_class_results.csv` — Table 7: per-class precision/recall/F1
- `cv_results.csv` / `cv_results.png` — grid search results (if `--grid-search`)

---

## Expected results (Table 6)

| Model                        | Accuracy | Reference            |
|------------------------------|----------|----------------------|
| **This implementation**      | **0.891**| —                    |
| NBSVM unigrams+bigrams       | 0.912    | Wang & Manning [21]  |
| SVM full-vocab TF-IDF        | 0.883    | Maas et al. [P5]     |
| SVM Linear TF-IDF            | 0.879    | Pang et al. [5]      |
| Logistic Regression TF-IDF   | 0.869    | Pang et al. [5]      |
| Naive Bayes TF-IDF           | 0.812    | Pang et al. [5]      |

Optimal hyperparameters (Table 5):
- Kernel: Linear
- C: 1.0
- n-gram range: (1, 2) — unigrams + bigrams
- max_features: 100,000

---

## Programmatic usage

```python
from preprocess import load_imdb
from features   import build_tfidf, transform
from classifier import SVMClassifier
from evaluate   import evaluate, plot_confusion_matrix

# 1. Load data
X_train, X_test, y_train, y_test = load_imdb("IMDB Dataset.csv")

# 2. TF-IDF features
vectorizer, X_train_tfidf = build_tfidf(X_train, ngram_range=(1,2), max_features=100_000)
X_test_tfidf = transform(vectorizer, X_test)

# 3. Train
clf = SVMClassifier(kernel="linear", C=1.0)
clf.fit(X_train_tfidf, y_train)

# 4. Predict and evaluate
y_pred  = clf.predict(X_test_tfidf)
results = evaluate(y_test, y_pred)

# 5. Inspect top features (linear kernel only)
print(clf.top_positive_features(vectorizer, n=10))
print(clf.top_negative_features(vectorizer, n=10))

# 6. Save for later
clf.save("svm_model.joblib")
vectorizer_path = "tfidf_vectorizer.joblib"

# 7. Load and predict on new text
from features import load_vectorizer
from preprocess import preprocess_text

vec = load_vectorizer("tfidf_vectorizer.joblib")
clf2 = SVMClassifier.load("svm_model.joblib")

new_review = "An absolute masterpiece. Every scene is breathtaking."
X_new = vec.transform([preprocess_text(new_review)])
print(clf2.predict(X_new))  # [1] = positive
```

---

## Hyperparameter grid search

```python
from classifier import SVMClassifier

best_params, cv_df = SVMClassifier.grid_search(
    X_train_tfidf, y_train,
    cv=5,
    verbose=True,
)
print(best_params)
# {'kernel': 'linear', 'C': 1.0, 'cv_score': 0.891, ...}
```

---

## Key implementation notes

- **Stopwords are NOT removed** — Pang et al. [5] showed removal degrades SVM by 0.4% because 'not', 'but' carry sentiment signal
- **No stemming** — negligible impact per Pang et al. [5] and Maas et al. [P5]
- **LinearSVC used for linear kernel** — significantly faster than SVC(kernel='linear') on large sparse matrices (LibLinear solver [28])
- **IDF fitted on training data only** — prevents information leakage from test set (Kohavi [24])
- **Stratified 5-fold CV** — preserves class balance in each fold (Kohavi [24])
