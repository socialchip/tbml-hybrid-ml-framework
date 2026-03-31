"""
meta_learner.py — Stacking Meta-Learner
========================================
Logistic Regression meta-learner trained on out-of-fold (OOF)
predictions from XGBoost and Random Forest base classifiers.

Stacking methodology (Wolpert, 1992):
  1. Split training data into K folds (K=5).
  2. For each fold: train base models on K-1 folds, predict on held-out fold.
  3. Collect OOF predictions as meta-features.
  4. Train meta-learner on meta-features → final TBML probability.

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
Reference: Wolpert, D.H. (1992). Stacked Generalization.
           Neural Networks, 5(2), 241–259. doi:10.1016/S0893-6080(05)80023-1
"""

import os
import numpy as np
import logging
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple

logger = logging.getLogger(__name__)


class StackingMetaLearner:
    """
    Stacking meta-learner for combining XGBoost and Random Forest predictions.

    Uses 5-fold cross-validation to generate out-of-fold predictions,
    then trains a Logistic Regression meta-learner on these OOF predictions.

    The classification threshold is set at 0.45 (recall-priority) to
    minimise missed TBML detections (Type II errors) in compliance contexts.

    Attributes:
        meta_model:   Fitted Logistic Regression meta-learner.
        scaler:       StandardScaler for meta-features.
        threshold:    Classification threshold (default: 0.45).
        is_fitted:    Whether the meta-learner has been trained.
        cv_folds:     Number of cross-validation folds.
        oof_preds:    Out-of-fold predictions (for diagnostics).
    """

    def __init__(self, config: dict):
        ml_cfg = config["supervised"]["meta_learner"]
        self.cv_folds     = ml_cfg.get("cv_folds", 5)
        self.max_iter     = ml_cfg.get("max_iter", 1000)
        self.random_state = ml_cfg.get("random_state", 42)
        self.threshold    = config["supervised"]["classification_threshold"]
        self.is_fitted    = False

        self.meta_model = LogisticRegression(
            max_iter     = self.max_iter,
            random_state = self.random_state,
            C            = 1.0,
            solver       = "lbfgs",
        )
        self.scaler   = StandardScaler()
        self.oof_preds = None

    def generate_oof_predictions(
        self,
        base_models: list,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> np.ndarray:
        """
        Generate out-of-fold predictions from all base models.

        Args:
            base_models: List of (name, model_instance) tuples.
                         Each model must implement predict_proba(X).
            X_train:     Training feature matrix.
            y_train:     Training labels.

        Returns:
            OOF meta-features: np.ndarray of shape (n_samples, n_models).
        """
        n_models = len(base_models)
        n_samples = len(X_train)
        oof_matrix = np.zeros((n_samples, n_models))

        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True,
                              random_state=self.random_state)

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            logger.info(f"  Meta-learner OOF fold {fold_idx + 1}/{self.cv_folds}...")
            X_fold_train = X_train[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val   = X_train[val_idx]

            for model_idx, (name, model) in enumerate(base_models):
                # Re-train base model on fold subset
                model_copy = joblib.loads(joblib.dumps(model))   # deep copy
                model_copy.fit(X_fold_train, y_fold_train)
                oof_matrix[val_idx, model_idx] = model_copy.predict_proba(X_fold_val)

        self.oof_preds = oof_matrix
        logger.info(f"OOF predictions generated: {oof_matrix.shape}")
        return oof_matrix

    def fit(self, oof_meta_features: np.ndarray,
            y_train: np.ndarray) -> "StackingMetaLearner":
        """
        Train the Logistic Regression meta-learner on OOF meta-features.

        Args:
            oof_meta_features: np.ndarray (n_samples, n_models).
            y_train:           Training labels.

        Returns:
            self (fitted meta-learner).
        """
        logger.info("Training stacking meta-learner (Logistic Regression) "
                    f"on {len(oof_meta_features):,} OOF predictions...")
        X_meta = self.scaler.fit_transform(oof_meta_features)
        self.meta_model.fit(X_meta, y_train)
        self.is_fitted = True

        train_proba = self.meta_model.predict_proba(X_meta)[:, 1]
        train_preds = (train_proba >= self.threshold).astype(int)
        from sklearn.metrics import f1_score
        train_f1 = f1_score(y_train, train_preds, zero_division=0)
        logger.info(f"Meta-learner OOF F1 (threshold={self.threshold}): {train_f1:.4f}")
        return self

    def predict_proba_from_base(self, base_model_probas: List[np.ndarray]) -> np.ndarray:
        """
        Generate final TBML probability from base model output probabilities.

        Args:
            base_model_probas: List of 1D probability arrays (one per base model).
                               Order must match the order used in fit().

        Returns:
            np.ndarray of final TBML probabilities.
        """
        assert self.is_fitted, "Meta-learner must be fitted before predicting."
        meta_features = np.column_stack(base_model_probas)
        meta_scaled   = self.scaler.transform(meta_features)
        return self.meta_model.predict_proba(meta_scaled)[:, 1]

    def predict(self, base_model_probas: List[np.ndarray]) -> np.ndarray:
        """Binary TBML prediction at the 0.45 threshold."""
        proba = self.predict_proba_from_base(base_model_probas)
        return (proba >= self.threshold).astype(int)

    def threshold_sensitivity_analysis(
        self,
        base_model_probas: List[np.ndarray],
        y_true: np.ndarray,
        thresholds: np.ndarray = np.arange(0.30, 0.70, 0.05)
    ) -> dict:
        """
        Evaluate F1, Precision, Recall across threshold values.
        Used to validate the optimal threshold choice (0.45).

        Args:
            base_model_probas: List of base model probability arrays.
            y_true:            True labels.
            thresholds:        Array of threshold values to test.

        Returns:
            Dictionary mapping threshold → {f1, precision, recall}.
        """
        from sklearn.metrics import f1_score, precision_score, recall_score

        proba = self.predict_proba_from_base(base_model_probas)
        results = {}
        for t in thresholds:
            preds = (proba >= t).astype(int)
            results[round(t, 2)] = {
                "f1":        round(f1_score(y_true, preds, zero_division=0), 4),
                "precision": round(precision_score(y_true, preds, zero_division=0), 4),
                "recall":    round(recall_score(y_true, preds, zero_division=0), 4),
            }
        return results

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.meta_model, os.path.join(path, "meta_learner.pkl"))
        joblib.dump(self.scaler, os.path.join(path, "meta_scaler.pkl"))
        joblib.dump({"threshold": self.threshold, "cv_folds": self.cv_folds},
                    os.path.join(path, "meta_config.pkl"))
        logger.info(f"Meta-learner saved to {path}")

    def load(self, path: str) -> "StackingMetaLearner":
        self.meta_model = joblib.load(os.path.join(path, "meta_learner.pkl"))
        self.scaler     = joblib.load(os.path.join(path, "meta_scaler.pkl"))
        meta_cfg        = joblib.load(os.path.join(path, "meta_config.pkl"))
        self.threshold  = meta_cfg["threshold"]
        self.cv_folds   = meta_cfg["cv_folds"]
        self.is_fitted  = True
        logger.info(f"Meta-learner loaded from {path}")
        return self
