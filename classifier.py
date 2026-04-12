"""
classifier.py — SVM training and hyperparameter optimisation for IMDB sentiment.

Implements the soft-margin linear SVM following Cortes & Vapnik [6] and
Joachims [7], using scikit-learn's SVC with the LibLinear solver [P6, Fan et al. 28].

Mathematical formulation (from paper):

  Primal (Eq. 11):
    min_{w,b,ξ}  (1/2)||w||² + C Σ ξ_i
    subject to:  y_i(w·x_i + b) ≥ 1 − ξ_i,  ξ_i ≥ 0

  Dual (Eq. 12):
    max_α  Σ α_i − (1/2) Σ_ij α_i α_j y_i y_j K(x_i, x_j)
    subject to: 0 ≤ α_i ≤ C,  Σ α_i y_i = 0

  Decision function (Eq. 13):
    f(x) = sign(Σ α_i y_i K(x_i, x) + b)

  Kernel functions (Eq. 15–17):
    Linear:     K(x_i, x_j) = x_i · x_j
    RBF:        K(x_i, x_j) = exp(−γ||x_i − x_j||²)
    Polynomial: K(x_i, x_j) = (γ x_i · x_j + r)^d

Hyperparameter grid (Hsu et al. [23], condensed per Smairi et al. [11]):
    C ∈ {0.01, 0.1, 1, 10, 100}
    kernel ∈ {linear, rbf, poly}

Cross-validation: stratified 5-fold (Kohavi [24]).
Scoring: macro-averaged F1 (Sokolova & Lapalme [27]).

Usage:
    from classifier import SVMClassifier

    clf = SVMClassifier(kernel="linear", C=1.0)
    clf.fit(X_train_tfidf, y_train)
    preds = clf.predict(X_test_tfidf)

    # Or run the full hyperparameter search:
    best_params, cv_results = SVMClassifier.grid_search(X_train_tfidf, y_train)
"""

import time
import joblib
import warnings
import numpy as np
import pandas as pd
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Hyperparameter grid (Table 4 of paper)
# ---------------------------------------------------------------------------

PARAM_GRID = {
    "linear": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "rbf":    {"C": [0.1, 1.0, 10.0], "gamma": [0.001, 0.01, 0.1]},
    "poly":   {"C": [0.1, 1.0], "degree": [2, 3], "gamma": [0.001, 0.01]},
}


class SVMClassifier:
    """
    Soft-margin SVM classifier wrapping scikit-learn SVC [P6].

    For the linear kernel, LinearSVC is used internally (LibLinear solver [28])
    which is significantly faster than SVC(kernel='linear') on large sparse
    matrices. Probability calibration via Platt scaling [29] is optional.

    Parameters
    ----------
    kernel : str
        Kernel type: 'linear', 'rbf', or 'poly'. Default 'linear'.
    C : float
        Regularisation constant. Default 1.0.
    gamma : str | float
        Kernel coefficient for RBF/poly. Default 'scale'.
    degree : int
        Degree for polynomial kernel. Default 3.
    calibrate : bool
        Wrap with CalibratedClassifierCV for probability outputs [29].
    random_state : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        kernel: str = "linear",
        C: float = 1.0,
        gamma="scale",
        degree: int = 3,
        calibrate: bool = False,
        random_state: int = 42,
    ):
        self.kernel       = kernel
        self.C            = C
        self.gamma        = gamma
        self.degree       = degree
        self.calibrate    = calibrate
        self.random_state = random_state
        self._model       = None
        self._train_time  = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X_train, y_train):
        """
        Train the SVM on TF-IDF feature matrix X_train.

        Uses LinearSVC for the linear kernel (faster LibLinear solver [28])
        and SVC for RBF and polynomial kernels.
        """
        print(f"Training SVM: kernel={self.kernel}, C={self.C}")
        t0 = time.time()

        if self.kernel == "linear":
            # LinearSVC: O(n) training vs O(n²) for SVC(kernel='linear')
            base = LinearSVC(
                C=self.C,
                max_iter=2000,
                random_state=self.random_state,
                dual=True,
            )
            if self.calibrate:
                self._model = CalibratedClassifierCV(base, cv=5, method="sigmoid")
            else:
                self._model = base
        else:
            self._model = SVC(
                kernel=self.kernel,
                C=self.C,
                gamma=self.gamma,
                degree=self.degree,
                probability=self.calibrate,
                random_state=self.random_state,
            )

        self._model.fit(X_train, y_train)
        self._train_time = time.time() - t0
        print(f"Training complete in {self._train_time:.1f}s\n")
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, X):
        """Return predicted class labels (0 or 1)."""
        self._check_fitted()
        return self._model.predict(X)

    def predict_proba(self, X):
        """
        Return class probability estimates.
        Only available when calibrate=True.
        """
        self._check_fitted()
        if not self.calibrate:
            raise RuntimeError(
                "Probabilities not available. Initialize with calibrate=True."
            )
        return self._model.predict_proba(X)

    def decision_function(self, X):
        """Return signed distance to the decision hyperplane."""
        self._check_fitted()
        return self._model.decision_function(X)

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------

    def cross_validate(
        self,
        X_train,
        y_train,
        cv: int = 5,
        scoring: str = "f1_macro",
    ) -> dict:
        """
        Stratified k-fold cross-validation on the training set (Kohavi [24]).

        Parameters
        ----------
        X_train : sparse matrix
            TF-IDF feature matrix for training data.
        y_train : list[int]
            Binary labels.
        cv : int
            Number of folds. Default 5 (Kohavi [24] recommendation).
        scoring : str
            sklearn scoring metric. Default 'f1_macro' (Sokolova & Lapalme [27]).

        Returns
        -------
        dict with keys: mean, std, scores (all per fold).
        """
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)

        if self.kernel == "linear":
            estimator = LinearSVC(
                C=self.C, max_iter=2000, random_state=self.random_state, dual=True
            )
        else:
            estimator = SVC(
                kernel=self.kernel, C=self.C, gamma=self.gamma, degree=self.degree,
                random_state=self.random_state,
            )

        scores = cross_val_score(
            estimator, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1
        )
        return {
            "mean":   round(float(scores.mean()), 4),
            "std":    round(float(scores.std()),  4),
            "scores": [round(s, 4) for s in scores.tolist()],
        }

    # ------------------------------------------------------------------
    # Grid search
    # ------------------------------------------------------------------

    @staticmethod
    def grid_search(
        X_train,
        y_train,
        param_grid: dict = None,
        cv: int = 5,
        scoring: str = "f1_macro",
        verbose: bool = True,
        random_state: int = 42,
    ) -> tuple:
        """
        Exhaustive hyperparameter grid search using stratified CV.

        Evaluates all kernel + C + gamma + degree combinations in PARAM_GRID
        following Hsu et al. [23], condensed per Smairi et al. [11].

        Parameters
        ----------
        X_train : sparse matrix
        y_train : list[int]
        param_grid : dict, optional
            Override the default PARAM_GRID.
        cv : int
            CV folds. Default 5.
        scoring : str
            Scoring metric. Default 'f1_macro'.
        verbose : bool
            Print progress. Default True.
        random_state : int

        Returns
        -------
        best_params : dict
            {'kernel': ..., 'C': ..., 'gamma': ..., 'degree': ..., 'cv_score': ...}
        results_df : pd.DataFrame
            Full results table, sorted by cv_score descending.
        """
        grid = param_grid or PARAM_GRID
        skf  = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

        rows = []
        best_score  = -1
        best_params = {}

        for kernel, params in grid.items():
            C_values     = params.get("C",      [1.0])
            gamma_values = params.get("gamma",  ["scale"])
            degree_values= params.get("degree", [3])

            for C in C_values:
                for gamma in gamma_values:
                    for degree in degree_values:
                        if kernel == "linear":
                            est = LinearSVC(
                                C=C, max_iter=2000, dual=True,
                                random_state=random_state
                            )
                            label = f"Linear C={C}"
                        elif kernel == "rbf":
                            est = SVC(kernel="rbf", C=C, gamma=gamma,
                                      random_state=random_state)
                            label = f"RBF C={C} γ={gamma}"
                        else:
                            est = SVC(kernel="poly", C=C, gamma=gamma,
                                      degree=degree, random_state=random_state)
                            label = f"Poly d={degree} C={C} γ={gamma}"

                        t0     = time.time()
                        scores = cross_val_score(
                            est, X_train, y_train,
                            cv=skf, scoring=scoring, n_jobs=-1
                        )
                        elapsed = time.time() - t0
                        mean_f1 = float(scores.mean())
                        std_f1  = float(scores.std())

                        row = {
                            "kernel": kernel, "C": C,
                            "gamma":  gamma,  "degree": degree,
                            "cv_mean_f1": round(mean_f1, 4),
                            "cv_std_f1":  round(std_f1,  4),
                            "time_s":     round(elapsed,  1),
                        }
                        rows.append(row)

                        if verbose:
                            print(
                                f"  {label:<30} "
                                f"F1={mean_f1:.4f} ±{std_f1:.4f}  "
                                f"({elapsed:.0f}s)"
                            )

                        if mean_f1 > best_score:
                            best_score  = mean_f1
                            best_params = {**row, "cv_score": mean_f1}

        results_df = pd.DataFrame(rows).sort_values("cv_mean_f1", ascending=False)

        if verbose:
            print(f"\nBest: kernel={best_params['kernel']}, "
                  f"C={best_params['C']}, cv_F1={best_score:.4f}")

        return best_params, results_df

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "svm_model.joblib"):
        """Persist the fitted model to disk."""
        self._check_fitted()
        joblib.dump(self, path)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path: str = "svm_model.joblib") -> "SVMClassifier":
        """Load a previously saved SVMClassifier."""
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_fitted(self):
        if self._model is None:
            raise RuntimeError("Model is not fitted. Call fit() first.")

    def top_positive_features(
        self, vectorizer, n: int = 20
    ) -> list[tuple]:
        """
        Return the n TF-IDF features most associated with the positive class.
        Only available for the linear kernel (weights are directly interpretable [13]).
        """
        self._check_fitted()
        if self.kernel != "linear":
            raise ValueError("Feature weights only available for linear kernel.")
        feature_names = vectorizer.get_feature_names_out()
        try:
            weights = self._model.coef_[0]
        except AttributeError:
            weights = self._model.base_estimator.coef_[0]
        top_idx = np.argsort(weights)[-n:][::-1]
        return [(feature_names[i], round(float(weights[i]), 4)) for i in top_idx]

    def top_negative_features(
        self, vectorizer, n: int = 20
    ) -> list[tuple]:
        """Return the n features most associated with the negative class."""
        self._check_fitted()
        if self.kernel != "linear":
            raise ValueError("Feature weights only available for linear kernel.")
        feature_names = vectorizer.get_feature_names_out()
        try:
            weights = self._model.coef_[0]
        except AttributeError:
            weights = self._model.base_estimator.coef_[0]
        bot_idx = np.argsort(weights)[:n]
        return [(feature_names[i], round(float(weights[i]), 4)) for i in bot_idx]
