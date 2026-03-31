"""
isolation_forest_model.py — Isolation Forest Anomaly Detector
==============================================================
Isolation Forest for transaction-level anomaly pre-screening.

Anomaly score formula (Liu et al., 2008):
  s(x, n) = 2^(-E[h(x)] / c(n))
  where E[h(x)] = expected path length across all isolation trees
        c(n)    = average path length of unsuccessful BST search

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
Reference: Liu, F.T., Ting, K.M., & Zhou, Z.H. (2008). Isolation Forest.
           IEEE ICDM 2008. https://doi.org/10.1109/ICDM.2008.17
"""

import os
import numpy as np
import logging
import joblib
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)


class IsolationForestDetector:
    """
    Isolation Forest-based Anomaly Detector for TBML pre-screening.

    Trained on the full (unlabeled) transaction dataset. Anomaly scores
    are computed for all transactions; those exceeding the gate threshold
    are passed to the supervised classification layer.

    Attributes:
        model:      Fitted sklearn IsolationForest.
        is_fitted:  Whether the model has been trained.
        config:     Model configuration dictionary.
    """

    def __init__(self, config: dict):
        if_cfg = config["anomaly_detection"]["isolation_forest"]
        self.n_estimators   = if_cfg.get("n_estimators", 500)
        self.contamination  = if_cfg.get("contamination", 0.05)
        self.max_samples    = if_cfg.get("max_samples", "auto")
        self.random_state   = if_cfg.get("random_state", 42)
        self.n_jobs         = if_cfg.get("n_jobs", -1)
        self.is_fitted      = False

        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """
        Fit Isolation Forest on the full transaction feature matrix.

        The contamination parameter is set to match the known TBML
        prevalence rate (5%) in the dataset.

        Args:
            X: Feature matrix (all transactions, unlabeled).

        Returns:
            self (fitted estimator).
        """
        logger.info(f"Fitting Isolation Forest on {len(X):,} transactions...")
        logger.info(f"  n_estimators: {self.n_estimators}")
        logger.info(f"  contamination: {self.contamination}")
        self.model.fit(X)
        self.is_fitted = True
        logger.info("Isolation Forest training complete.")
        return self

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Return normalized anomaly scores in [0, 1].

        sklearn's IsolationForest.decision_function() returns negative
        scores for anomalies. We normalize to [0,1] where 1 = most anomalous.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray of anomaly scores ∈ [0, 1].
        """
        assert self.is_fitted, "Model must be fitted before scoring."
        raw_scores = self.model.decision_function(X)      # more negative = more anomalous
        # Invert and normalize to [0, 1]
        scores = -raw_scores
        s_min, s_max = scores.min(), scores.max()
        if s_max > s_min:
            scores = (scores - s_min) / (s_max - s_min)
        return scores.clip(0, 1).round(6)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Binary prediction: 1 = anomalous (TBML candidate), 0 = normal.

        sklearn IsolationForest returns: -1 (anomaly), +1 (normal).
        We remap to: 1 (anomaly), 0 (normal).

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray of binary predictions {0, 1}.
        """
        assert self.is_fitted, "Model must be fitted before predicting."
        raw = self.model.predict(X)
        return ((raw == -1).astype(int))

    def save(self, path: str) -> None:
        """Save model to disk."""
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model, os.path.join(path, "isolation_forest.pkl"))
        logger.info(f"Isolation Forest saved to {path}")

    def load(self, path: str) -> "IsolationForestDetector":
        """Load model from disk."""
        self.model     = joblib.load(os.path.join(path, "isolation_forest.pkl"))
        self.is_fitted = True
        logger.info(f"Isolation Forest loaded from {path}")
        return self
