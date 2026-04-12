"""
main.py — End-to-end TF-IDF SVM pipeline for IMDB sentiment classification.

Reproduces the results of the paper:
  "Sentiment Classification of Movie Reviews Using TF-IDF Feature
   Extraction and Support Vector Machines on the IMDB 50K Dataset"
  KES 2025

Pipeline stages:
  1. Load and preprocess IMDB 50K dataset [P1, P2, P5]
  2. Fit TF-IDF features on training data [P6, Salton & Buckley 17]
  3. (Optional) Run hyperparameter grid search [Hsu et al. 23, Kohavi 24]
  4. Train optimal SVM (Linear, C=1.0, unigrams+bigrams, 100K features)
  5. Evaluate on held-out test set [Sokolova & Lapalme 27]
  6. Generate all outputs: reports, plots, saved model

Expected results (Table 6):
  Accuracy=0.891, Precision=0.887, Recall=0.895, F1=0.891, MSE=0.109

Usage:
  # Quick run (skip grid search):
    python main.py --csv "IMDB Dataset.csv"

  # Full run with hyperparameter search:
    python main.py --csv "IMDB Dataset.csv" --grid-search

  # Evaluate a previously saved model:
    python main.py --csv "IMDB Dataset.csv" --load-model svm_model.joblib

Dataset download:
  https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
"""

import argparse
import time
from pathlib import Path

from preprocess  import load_imdb
from features    import build_tfidf, transform, top_features_by_idf, save_vectorizer
from classifier  import SVMClassifier
from evaluate    import (
    evaluate,
    compare_to_baselines,
    per_class_table,
    plot_confusion_matrix,
    plot_top_features,
    plot_cv_results,
)


# ---------------------------------------------------------------------------
# Optimal hyperparameters from grid search (Table 5)
# ---------------------------------------------------------------------------
OPTIMAL_PARAMS = {
    "kernel":       "linear",
    "C":            1.0,
    "ngram_range":  (1, 2),
    "max_features": 100_000,
}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    csv_path: str,
    run_grid_search: bool = False,
    load_model_path: str = None,
    output_dir: str = "outputs",
):
    """
    Full end-to-end pipeline.

    Parameters
    ----------
    csv_path        : Path to IMDB CSV file.
    run_grid_search : If True, run hyperparameter search before final training.
    load_model_path : If provided, load a saved model instead of retraining.
    output_dir      : Directory for all output files.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    total_t0 = time.time()

    # ── Stage 1: Load and preprocess ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Stage 1: Data loading and preprocessing")
    print("=" * 60)
    X_train, X_test, y_train, y_test = load_imdb(csv_path)

    # ── Stage 2: TF-IDF feature extraction ──────────────────────────────────
    print("\n" + "=" * 60)
    print("  Stage 2: TF-IDF feature extraction")
    print("=" * 60)
    vectorizer, X_train_tfidf = build_tfidf(
        X_train,
        ngram_range  = OPTIMAL_PARAMS["ngram_range"],
        max_features = OPTIMAL_PARAMS["max_features"],
    )
    X_test_tfidf = transform(vectorizer, X_test)
    save_vectorizer(vectorizer, str(out / "tfidf_vectorizer.joblib"))

    print("\nTop 10 highest-IDF terms:")
    for term, score in top_features_by_idf(vectorizer, n=10):
        print(f"  {term:<30} IDF={score}")

    # ── Stage 3: Hyperparameter search (optional) ───────────────────────────
    cv_results_df = None
    if run_grid_search:
        print("\n" + "=" * 60)
        print("  Stage 3: Hyperparameter grid search (5-fold CV)")
        print("  [This will take ~48 minutes on CPU — see Table 4 in paper]")
        print("=" * 60)
        best_params, cv_results_df = SVMClassifier.grid_search(
            X_train_tfidf, y_train, cv=5, verbose=True
        )
        cv_results_df.to_csv(str(out / "cv_results.csv"), index=False)
        print(f"\nCV results saved to {out / 'cv_results.csv'}")
        plot_cv_results(cv_results_df, save_path=str(out / "cv_results.png"))
    else:
        print("\n[Skipping grid search — using optimal params from paper (Table 5)]")
        print(f"  kernel={OPTIMAL_PARAMS['kernel']}, C={OPTIMAL_PARAMS['C']}, "
              f"ngram_range={OPTIMAL_PARAMS['ngram_range']}, "
              f"max_features={OPTIMAL_PARAMS['max_features']:,}")

    # ── Stage 4: Train final model ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Stage 4: Training final SVM")
    print("=" * 60)

    if load_model_path:
        print(f"Loading saved model from {load_model_path}")
        clf = SVMClassifier.load(load_model_path)
    else:
        clf = SVMClassifier(
            kernel = OPTIMAL_PARAMS["kernel"],
            C      = OPTIMAL_PARAMS["C"],
        )
        clf.fit(X_train_tfidf, y_train)
        clf.save(str(out / "svm_model.joblib"))

    # ── Stage 5: Evaluate on held-out test set ───────────────────────────────
    print("\n" + "=" * 60)
    print("  Stage 5: Evaluation on held-out test set (25,000 reviews)")
    print("=" * 60)
    y_pred = clf.predict(X_test_tfidf)

    results = evaluate(y_pred=y_pred, y_true=y_test, label="SVM Linear TF-IDF (this work)")

    baseline_df = compare_to_baselines(results)
    baseline_df.to_csv(str(out / "comparison_baselines.csv"), index=False)

    per_class_df = per_class_table(results)
    per_class_df.to_csv(str(out / "per_class_results.csv"), index=False)

    # ── Stage 6: Generate plots ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Stage 6: Generating plots")
    print("=" * 60)

    plot_confusion_matrix(
        y_test, y_pred,
        save_path=str(out / "confusion_matrix.png"),
    )

    if OPTIMAL_PARAMS["kernel"] == "linear":
        plot_top_features(
            clf, vectorizer, n=20,
            save_path=str(out / "top_features.png"),
        )

    if cv_results_df is not None:
        plot_cv_results(
            cv_results_df,
            save_path=str(out / "cv_results.png"),
        )

    # ── Summary ──────────────────────────────────────────────────────────────
    total_time = time.time() - total_t0
    print("\n" + "=" * 60)
    print("  Pipeline complete")
    print("=" * 60)
    print(f"  Total time  : {total_time:.1f}s")
    print(f"  Accuracy    : {results['accuracy']}")
    print(f"  Precision   : {results['precision']}")
    print(f"  Recall      : {results['recall']}")
    print(f"  F1-Score    : {results['f1']}")
    print(f"  MSE         : {results['mse']}")
    print(f"\n  Outputs saved to: {out.resolve()}/")
    print(f"    tfidf_vectorizer.joblib")
    print(f"    svm_model.joblib")
    print(f"    confusion_matrix.png")
    print(f"    top_features.png")
    print(f"    comparison_baselines.csv")
    print(f"    per_class_results.csv")
    if cv_results_df is not None:
        print(f"    cv_results.csv")
        print(f"    cv_results.png")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="TF-IDF SVM sentiment classification on IMDB 50K"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="IMDB Dataset.csv",
        help="Path to the IMDB CSV file (default: 'IMDB Dataset.csv')",
    )
    parser.add_argument(
        "--grid-search",
        action="store_true",
        default=False,
        help="Run full hyperparameter grid search (~48 min on CPU)",
    )
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Path to a saved SVMClassifier .joblib to skip retraining",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for all output files (default: 'outputs/')",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        csv_path        = args.csv,
        run_grid_search = args.grid_search,
        load_model_path = args.load_model,
        output_dir      = args.output_dir,
    )
