"""
supervised_models.py — XGBoost & Random Forest Classifiers
===========================================================
Supervised ensemble classifiers for TBML binary classification.

Bayesian-optimized hyperparameters (Optuna, 100 trials):
  XGBoost: n_estimators=1200, max_depth=8, lr=0.035,
           scale_pos_weight=18.0, subsample=0.85
  RF:      n_estimators=800, max_depth=None, class_weight='balanced_subsample'

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
References:
  Chen & Guestrin (2016). XGBoost. ACM KDD. doi:10.1145/2939672.2939785
  Breiman (2001). Random Forests. Machine Learning, 45(1), 5–32.
  Batista et al. (2004). SMOTE-ENN. ACM SIGKDD Explorations, 6(1).
"""

import os
import numpy as np
import logging
import joblib
from typing import Optional, Tuple

from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from imblearn.combine import SMOTEENN

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logging.warning("XGBoost not installed. Install with: pip install xgboost")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

logger = logging.getLogger(__name__)


# ─── RESAMPLING ──────────────────────────────────────────────────────────────

def apply_smote_enn(X_train: np.ndarray, y_train: np.ndarray,
                    config: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE-ENN resampling to address class imbalance.

    SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic
    TBML examples; ENN (Edited Nearest Neighbours) removes noisy majority
    samples. Target ratio: 1:4 TBML-to-normal.

    Reference: Batista et al. (2004). ACM SIGKDD Explorations, 6(1), 20–29.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        config:  Configuration dictionary.

    Returns:
        Tuple (X_resampled, y_resampled).
    """
    cfg         = config["supervised"]["resampling"]
    target_ratio = cfg.get("target_ratio", 0.25)   # 1:4 TBML-to-normal
    random_state = cfg.get("random_state", 42)

    logger.info(f"Applying SMOTE-ENN resampling "
                f"(target ratio: {target_ratio:.2f}; "
                f"original TBML rate: {y_train.mean():.3f})...")

    smote_enn = SMOTEENN(
        sampling_strategy=target_ratio,
        random_state=random_state
    )
    X_res, y_res = smote_enn.fit_resample(X_train, y_train)

    logger.info(f"Resampled: {len(X_res):,} samples | "
                f"TBML rate: {y_res.mean():.3f}")
    return X_res, y_res


# ─── XGBOOST CLASSIFIER ──────────────────────────────────────────────────────

class XGBoostTBMLClassifier:
    """
    XGBoost-based TBML Classifier.

    Bayesian hyperparameter-optimized XGBoost model with SMOTE-ENN
    resampling for class imbalance handling.

    Attributes:
        model:       Fitted XGBoost classifier.
        is_fitted:   Whether the model has been trained.
        best_params: Optimized hyperparameter dictionary.
        threshold:   Classification threshold (default: 0.45).
    """

    def __init__(self, config: dict):
        self.cfg       = config["supervised"]["xgboost"]
        self.threshold = config["supervised"]["classification_threshold"]
        self.is_fitted = False
        self.best_params = {}

        self.model = self._build_model(self.cfg)

    def _build_model(self, params: dict):
        if not XGB_AVAILABLE:
            from sklearn.ensemble import GradientBoostingClassifier
            logger.warning("Using sklearn GradientBoosting as XGBoost fallback.")
            return GradientBoostingClassifier(
                n_estimators=min(params.get("n_estimators", 200), 300),
                max_depth=params.get("max_depth", 5),
                learning_rate=params.get("learning_rate", 0.035),
                subsample=params.get("subsample", 0.85),
                random_state=42,
            )
        return xgb.XGBClassifier(
            n_estimators      = params.get("n_estimators", 1200),
            max_depth         = params.get("max_depth", 8),
            learning_rate     = params.get("learning_rate", 0.035),
            subsample         = params.get("subsample", 0.85),
            colsample_bytree  = params.get("colsample_bytree", 0.75),
            scale_pos_weight  = params.get("scale_pos_weight", 18.0),
            min_child_weight  = params.get("min_child_weight", 5),
            reg_alpha         = params.get("reg_alpha", 0.1),
            reg_lambda        = params.get("reg_lambda", 1.5),
            eval_metric       = "auc",
            use_label_encoder = False,
            random_state      = 42,
            n_jobs            = -1,
        )

    def optimize_hyperparameters(self, X_train: np.ndarray, y_train: np.ndarray,
                                  X_val: np.ndarray, y_val: np.ndarray,
                                  n_trials: int = 100) -> dict:
        """
        Bayesian hyperparameter optimization using Optuna.

        Args:
            X_train, y_train: Training data.
            X_val, y_val:     Validation data for evaluation.
            n_trials:         Number of optimization trials.

        Returns:
            Best hyperparameter dictionary.
        """
        if not OPTUNA_AVAILABLE or not XGB_AVAILABLE:
            logger.warning("Optuna/XGBoost not available. Using default hyperparameters.")
            return self.cfg

        from sklearn.metrics import f1_score

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators", 300, 1500),
                "max_depth":        trial.suggest_int("max_depth", 4, 12),
                "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 5.0, 25.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 1.0),
                "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 5.0),
            }
            model = self._build_model(params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            proba = model.predict_proba(X_val)[:, 1]
            preds = (proba >= self.threshold).astype(int)
            return f1_score(y_val, preds, zero_division=0)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        self.best_params = study.best_params
        logger.info(f"Best HPO F1: {study.best_value:.4f}")
        logger.info(f"Best params: {self.best_params}")

        self.model = self._build_model(self.best_params)
        return self.best_params

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "XGBoostTBMLClassifier":
        """
        Train the XGBoost classifier.

        Args:
            X_train, y_train: Training data (post-SMOTE-ENN).
            X_val, y_val:     Optional validation data for early stopping.

        Returns:
            self (fitted classifier).
        """
        logger.info(f"Training XGBoost on {len(X_train):,} samples "
                    f"(TBML rate: {y_train.mean():.3f})...")

        fit_kwargs = {}
        if X_val is not None and XGB_AVAILABLE:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["verbose"] = 100

        self.model.fit(X_train, y_train, **fit_kwargs)
        self.is_fitted = True
        logger.info("XGBoost training complete.")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return TBML probability scores."""
        assert self.is_fitted, "Model must be fitted first."
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary prediction using the 0.45 recall-priority threshold."""
        proba = self.predict_proba(X)
        return (proba >= self.threshold).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model, os.path.join(path, "xgboost_model.pkl"))
        joblib.dump({"threshold": self.threshold, "best_params": self.best_params},
                    os.path.join(path, "xgboost_meta.pkl"))
        logger.info(f"XGBoost model saved to {path}")

    def load(self, path: str) -> "XGBoostTBMLClassifier":
        self.model = joblib.load(os.path.join(path, "xgboost_model.pkl"))
        meta = joblib.load(os.path.join(path, "xgboost_meta.pkl"))
        self.threshold   = meta["threshold"]
        self.best_params = meta.get("best_params", {})
        self.is_fitted   = True
        logger.info(f"XGBoost model loaded from {path}")
        return self


# ─── RANDOM FOREST CLASSIFIER ────────────────────────────────────────────────

class RandomForestTBMLClassifier:
    """
    Random Forest TBML Classifier.

    Provides ensemble diversity through independently-grown decision trees
    with balanced subsampling for class imbalance handling.

    Reference: Breiman (2001). Random Forests. Machine Learning, 45(1), 5–32.

    Attributes:
        model:       Fitted sklearn RandomForestClassifier.
        is_fitted:   Whether the model has been trained.
        threshold:   Classification threshold (0.45).
    """

    def __init__(self, config: dict):
        cfg = config["supervised"]["random_forest"]
        self.threshold = config["supervised"]["classification_threshold"]
        self.is_fitted = False

        self.model = RandomForestClassifier(
            n_estimators    = cfg.get("n_estimators", 800),
            max_depth       = cfg.get("max_depth", None),
            min_samples_split = cfg.get("min_samples_split", 10),
            min_samples_leaf  = cfg.get("min_samples_leaf", 4),
            max_features      = cfg.get("max_features", "sqrt"),
            class_weight      = cfg.get("class_weight", "balanced_subsample"),
            random_state      = 42,
            n_jobs            = -1,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "RandomForestTBMLClassifier":
        """Train Random Forest classifier."""
        logger.info(f"Training Random Forest on {len(X_train):,} samples...")
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        logger.info("Random Forest training complete.")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Model must be fitted first."
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba >= self.threshold).astype(int)

    def get_feature_importance(self, feature_names: list) -> np.ndarray:
        """Return feature importances from the trained RF model."""
        return self.model.feature_importances_

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.model, os.path.join(path, "random_forest_model.pkl"))
        logger.info(f"Random Forest saved to {path}")

    def load(self, path: str) -> "RandomForestTBMLClassifier":
        self.model     = joblib.load(os.path.join(path, "random_forest_model.pkl"))
        self.is_fitted = True
        logger.info(f"Random Forest loaded from {path}")
        return self
