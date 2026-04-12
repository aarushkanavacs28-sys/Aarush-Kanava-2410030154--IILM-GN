"""
evaluate.py — Evaluation metrics and visualisations for IMDB SVM classifier.

Implements all five evaluation metrics from the paper (Eq. 18–22),
following Sokolova & Lapalme [27]:

  Accuracy  = (TP + TN) / (TP + TN + FP + FN)              [Eq. 18]
  Precision = TP / (TP + FP)                                [Eq. 19]
  Recall    = TP / (TP + FN)                                [Eq. 20]
  F1        = 2 * Precision * Recall / (Precision + Recall) [Eq. 21]
  MSE       = (1/N) Σ (y_i − ŷ_i)²                         [Eq. 22]

Outputs:
  - Console report (classification_report format)
  - Confusion matrix plot (saved as PNG)
  - Per-class results table (saved as CSV)
  - Comparison table against published baselines (Table 6)
  - Top positive/negative feature plot (linear kernel only)

Usage:
    from evaluate import evaluate, plot_confusion_matrix, plot_top_features

    results = evaluate(y_test, y_pred, label="SVM Linear TF-IDF")
    plot_confusion_matrix(y_test, y_pred, save_path="confusion_matrix.png")
    plot_top_features(clf, vectorizer, save_path="top_features.png")
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    classification_report,
    confusion_matrix,
)


# Published baselines for comparison (Table 6 of paper)
BASELINES = [
    {"Model": "SVM Linear TF-IDF [5]",       "Accuracy": 0.879, "Reference": "Pang et al. [5]"},
    {"Model": "SVM full-vocab TF-IDF [P5]",  "Accuracy": 0.883, "Reference": "Maas et al. [P5]"},
    {"Model": "NBSVM unigrams+bigrams [21]",  "Accuracy": 0.912, "Reference": "Wang & Manning [21]"},
    {"Model": "Logistic Regression TF-IDF",   "Accuracy": 0.869, "Reference": "Pang et al. [5]"},
    {"Model": "Naive Bayes TF-IDF",           "Accuracy": 0.812, "Reference": "Pang et al. [5]"},
]


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate(
    y_true: list,
    y_pred: list,
    label: str = "Model",
    verbose: bool = True,
) -> dict:
    """
    Compute all five evaluation metrics from the paper.

    Parameters
    ----------
    y_true : list[int]   Ground-truth labels (0 or 1).
    y_pred : list[int]   Predicted labels.
    label  : str         Model name for display purposes.
    verbose: bool        Print the full classification report.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, mse,
                    tp, tn, fp, fn, per_class.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro")
    rec  = recall_score(y_true, y_pred, average="macro")
    f1   = f1_score(y_true, y_pred, average="macro")
    mse  = mean_squared_error(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    report = classification_report(
        y_true, y_pred,
        target_names=["Negative (0)", "Positive (1)"],
        output_dict=True,
    )

    results = {
        "model":     label,
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
        "mse":       round(mse,  4),
        "tp": int(tp), "tn": int(tn),
        "fp": int(fp), "fn": int(fn),
        "per_class": report,
    }

    if verbose:
        print("=" * 60)
        print(f"  Evaluation results: {label}")
        print("=" * 60)
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f}  (macro)")
        print(f"  Recall    : {rec:.4f}  (macro)")
        print(f"  F1-Score  : {f1:.4f}  (macro)")
        print(f"  MSE       : {mse:.4f}")
        print("-" * 60)
        print(f"  Confusion matrix:")
        print(f"    TP={tp:,}  FP={fp:,}")
        print(f"    FN={fn:,}  TN={tn:,}")
        print("-" * 60)
        print(classification_report(
            y_true, y_pred,
            target_names=["Negative (0)", "Positive (1)"]
        ))

    return results


def compare_to_baselines(results: dict) -> pd.DataFrame:
    """
    Compare this model's accuracy to published baselines (Table 6).

    Parameters
    ----------
    results : dict
        Output of evaluate().

    Returns
    -------
    pd.DataFrame sorted by Accuracy descending.
    """
    rows = [
        {
            "Model":    results["model"],
            "Accuracy": results["accuracy"],
            "Reference": "This work",
        }
    ] + BASELINES

    df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    df["Accuracy"] = df["Accuracy"].map(lambda x: f"{x:.3f}")
    print("\nComparison with published baselines (Table 6):")
    print(df.to_string(index=False))
    return df


def per_class_table(results: dict) -> pd.DataFrame:
    """
    Format per-class precision/recall/F1 as a DataFrame (Table 7).
    """
    pc = results["per_class"]
    rows = []
    for cls in ["Negative (0)", "Positive (1)"]:
        r = pc[cls]
        rows.append({
            "Class":     cls,
            "Precision": round(r["precision"], 3),
            "Recall":    round(r["recall"],    3),
            "F1":        round(r["f1-score"],  3),
            "Support":   int(r["support"]),
        })
    df = pd.DataFrame(rows)
    print("\nPer-class results (Table 7):")
    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true,
    y_pred,
    save_path: str = "confusion_matrix.png",
    title: str = "Confusion Matrix — IMDB SVM",
):
    """
    Plot and save a labelled confusion matrix heatmap.

    Parameters
    ----------
    y_true    : Ground-truth labels.
    y_pred    : Predicted labels.
    save_path : Output file path.
    title     : Plot title.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix saved to {save_path}")


def plot_top_features(
    clf,
    vectorizer,
    n: int = 20,
    save_path: str = "top_features.png",
):
    """
    Plot the top n positive and negative SVM weight features.
    Only available for linear kernel (interpretable weights [13]).

    Parameters
    ----------
    clf        : Fitted SVMClassifier with kernel='linear'.
    vectorizer : Fitted TfidfVectorizer.
    n          : Number of features per class. Default 20.
    save_path  : Output file path.
    """
    pos_features = clf.top_positive_features(vectorizer, n=n)
    neg_features = clf.top_negative_features(vectorizer, n=n)

    pos_terms   = [f[0] for f in pos_features]
    pos_weights = [f[1] for f in pos_features]
    neg_terms   = [f[0] for f in neg_features]
    neg_weights = [f[1] for f in neg_features]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Positive features
    ax1.barh(pos_terms[::-1], pos_weights[::-1], color="#3a86ff", edgecolor="white")
    ax1.set_title(f"Top {n} Positive Features", fontsize=12, pad=10)
    ax1.set_xlabel("SVM Weight", fontsize=11)
    ax1.axvline(0, color="gray", linewidth=0.8)
    ax1.tick_params(axis="y", labelsize=9)

    # Negative features
    ax2.barh(neg_terms[::-1], neg_weights[::-1], color="#ef476f", edgecolor="white")
    ax2.set_title(f"Top {n} Negative Features", fontsize=12, pad=10)
    ax2.set_xlabel("SVM Weight", fontsize=11)
    ax2.axvline(0, color="gray", linewidth=0.8)
    ax2.tick_params(axis="y", labelsize=9)

    plt.suptitle("Most Discriminative TF-IDF Features (Linear SVM)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Feature importance plot saved to {save_path}")


def plot_cv_results(
    cv_results_df: pd.DataFrame,
    save_path: str = "cv_results.png",
):
    """
    Plot cross-validation F1 scores from the hyperparameter grid search (Table 5).

    Parameters
    ----------
    cv_results_df : pd.DataFrame
        Output of SVMClassifier.grid_search() results_df.
    save_path     : Output file path.
    """
    df = cv_results_df.copy()
    df["config"] = df.apply(
        lambda r: f"{r['kernel']} C={r['C']}", axis=1
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#3a86ff" if k == "linear" else "#ef476f" if k == "rbf" else "#06d6a0"
              for k in df["kernel"]]
    bars = ax.barh(df["config"], df["cv_mean_f1"], color=colors, edgecolor="white")
    ax.errorbar(
        df["cv_mean_f1"],
        range(len(df)),
        xerr=df["cv_std_f1"],
        fmt="none",
        color="gray",
        capsize=3,
        linewidth=1,
    )
    ax.set_xlabel("CV Macro F1", fontsize=11)
    ax.set_title("Hyperparameter Grid Search — 5-fold CV F1 (Table 5)", fontsize=12)
    ax.axvline(df["cv_mean_f1"].max(), color="black", linewidth=1, linestyle="--",
               label=f"Best: {df['cv_mean_f1'].max():.4f}")
    ax.legend(fontsize=10)
    ax.set_xlim(0.75, df["cv_mean_f1"].max() + 0.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"CV results plot saved to {save_path}")
