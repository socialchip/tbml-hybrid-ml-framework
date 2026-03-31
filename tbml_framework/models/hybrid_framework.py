"""
hybrid_framework.py — Master HML Framework Orchestrator
========================================================
Four-layer Hybrid Machine Learning pipeline for TBML detection:

  Layer 1: Data ingestion & feature engineering (features/pipeline.py)
  Layer 2: Unsupervised anomaly screening
             ├── Isolation Forest    → s_IF(x)
             ├── Autoencoder         → s_AE(x)
             └── Composite score     A(x) = 0.5·s_IF + 0.5·s_AE
  Layer 3: Supervised classification (gated by A(x) ≥ 0.50)
             ├── XGBoost             → P_XGB(TBML|x)
             ├── Random Forest       → P_RF(TBML|x)
             └── Stacking meta-learner → P_final(TBML|x)
  Layer 4: Explainability (SHAP) + STR narrative generation

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
"""

import os
import numpy as np
import pandas as pd
import logging
from typing import Optional, Tuple, Dict

from sklearn.preprocessing import StandardScaler

from models.isolation_forest_model import IsolationForestDetector
from models.autoencoder_model       import AutoencoderAnomalyDetector
from models.supervised_models       import (XGBoostTBMLClassifier,
                                            RandomForestTBMLClassifier,
                                            apply_smote_enn)
from models.meta_learner            import StackingMetaLearner
from features.pipeline              import build_feature_matrix, get_feature_columns
from evaluation.metrics             import TBMLEvaluator

logger = logging.getLogger(__name__)


class HybridTBMLFramework:
    """
    Master orchestrator for the four-layer Hybrid ML TBML Detection Framework.

    Attributes:
        config:        Configuration dictionary.
        scaler:        StandardScaler for feature normalisation.
        iso_forest:    Layer 2 — Isolation Forest detector.
        autoencoder:   Layer 2 — Autoencoder anomaly detector.
        xgb_model:     Layer 3 — XGBoost classifier.
        rf_model:      Layer 3 — Random Forest classifier.
        meta_learner:  Layer 3 — Stacking meta-learner.
        is_fitted:     Whether the framework has been trained.
        feature_cols:  List of feature column names.
    """

    def __init__(self, config: dict):
        self.config       = config
        self.scaler       = StandardScaler()
        self.iso_forest   = IsolationForestDetector(config)
        self.autoencoder  = AutoencoderAnomalyDetector(config)
        self.xgb_model    = XGBoostTBMLClassifier(config)
        self.rf_model     = RandomForestTBMLClassifier(config)
        self.meta_learner = StackingMetaLearner(config)
        self.evaluator    = TBMLEvaluator(config)
        self.is_fitted    = False
        self.feature_cols = []

        # Gate threshold for anomaly screening
        self.gate_threshold = config["anomaly_detection"]["gate_threshold"]
        self.if_weight      = config["anomaly_detection"]["isolation_forest_weight"]
        self.ae_weight      = config["anomaly_detection"]["autoencoder_weight"]

        logger.info("HybridTBMLFramework initialised.")

    # ─── FEATURE PREPARATION ─────────────────────────────────────────────

    def _prepare_features(self, df: pd.DataFrame,
                           fit_scaler: bool = False) -> np.ndarray:
        """
        Extract and scale feature matrix from transaction DataFrame.

        Args:
            df:          Transaction DataFrame (with engineered features).
            fit_scaler:  If True, fit the scaler on this data.

        Returns:
            np.ndarray: Scaled feature matrix.
        """
        self.feature_cols = get_feature_columns(df)
        X = df[self.feature_cols].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

        if fit_scaler:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        return X

    # ─── LAYER 2: COMPOSITE ANOMALY SCORE ────────────────────────────────

    def _compute_anomaly_scores(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute composite anomaly score A(x) from IF and AE scores.

        A(x) = w_IF · s_IF(x) + w_AE · s_AE(x)

        Args:
            X: Scaled feature matrix.

        Returns:
            Tuple (s_if, s_ae, composite_score) — all ∈ [0, 1].
        """
        s_if  = self.iso_forest.anomaly_scores(X)
        s_ae  = self.autoencoder.anomaly_scores(X)
        a_x   = self.if_weight * s_if + self.ae_weight * s_ae
        return s_if, s_ae, a_x

    # ─── MAIN TRAINING PIPELINE ──────────────────────────────────────────

    def fit(self,
            train_df: pd.DataFrame,
            val_df:   pd.DataFrame,
            optimize_hpo: bool = False) -> "HybridTBMLFramework":
        """
        Train the complete four-layer HML framework.

        Args:
            train_df:     Training transaction DataFrame (with features).
            val_df:       Validation DataFrame.
            optimize_hpo: If True, run Bayesian HPO for XGBoost (slow).

        Returns:
            self (fitted framework).
        """
        logger.info("=" * 60)
        logger.info("TRAINING HYBRID TBML FRAMEWORK")
        logger.info("=" * 60)

        # ── Prepare feature matrices ──────────────────────────────────
        X_train = self._prepare_features(train_df, fit_scaler=True)
        y_train = train_df["tbml_label"].values.astype(int)
        X_val   = self._prepare_features(val_df, fit_scaler=False)
        y_val   = val_df["tbml_label"].values.astype(int)

        logger.info(f"Training set: {len(X_train):,} | TBML rate: {y_train.mean():.3f}")
        logger.info(f"Validation set: {len(X_val):,} | TBML rate: {y_val.mean():.3f}")

        # ── Layer 2a: Isolation Forest (full unlabeled dataset) ────────
        logger.info("\n[Layer 2a] Training Isolation Forest...")
        self.iso_forest.fit(X_train)

        # ── Layer 2b: Autoencoder (normal transactions only) ──────────
        logger.info("\n[Layer 2b] Training Autoencoder on normal transactions...")
        X_normal = X_train[y_train == 0]
        X_val_normal = X_val[y_val == 0]
        self.autoencoder.fit(X_normal, X_val_normal)

        # ── Layer 3: SMOTE-ENN resampling ─────────────────────────────
        logger.info("\n[Layer 3] Applying SMOTE-ENN resampling...")
        X_res, y_res = apply_smote_enn(X_train, y_train, self.config)

        # ── Layer 3a: XGBoost (optionally with HPO) ────────────────────
        logger.info("\n[Layer 3a] Training XGBoost classifier...")
        if optimize_hpo:
            logger.info("Running Bayesian hyperparameter optimization (100 trials)...")
            self.xgb_model.optimize_hyperparameters(X_res, y_res, X_val, y_val)
        self.xgb_model.fit(X_res, y_res, X_val, y_val)

        # ── Layer 3b: Random Forest ────────────────────────────────────
        logger.info("\n[Layer 3b] Training Random Forest classifier...")
        self.rf_model.fit(X_res, y_res)

        # ── Layer 3c: Stacking meta-learner (5-fold OOF) ──────────────
        logger.info("\n[Layer 3c] Generating OOF predictions for meta-learner...")
        base_models = [
            ("xgboost", self.xgb_model),
            ("rf",      self.rf_model),
        ]
        oof_preds = self.meta_learner.generate_oof_predictions(base_models, X_res, y_res)
        self.meta_learner.fit(oof_preds, y_res)

        self.is_fitted = True

        # ── Validation evaluation ──────────────────────────────────────
        logger.info("\n[Validation] Evaluating on validation set...")
        val_results = self.evaluate(X_val, y_val, dataset_name="Validation")
        logger.info(f"  Val AUC-ROC : {val_results['auc_roc']:.4f}")
        logger.info(f"  Val F1      : {val_results['f1_score']:.4f}")
        logger.info(f"  Val FPR     : {val_results['false_positive_rate']:.4f}")

        logger.info("\n[Training Complete] Hybrid TBML Framework is ready.")
        logger.info("=" * 60)
        return self

    # ─── INFERENCE PIPELINE ──────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run full inference pipeline for a feature matrix.

        Layer 2: Compute anomaly scores → gate transactions.
        Layer 3: Score gated transactions → final TBML probability.
        All transactions receive final probabilities; ungated receive
        the composite anomaly score as a conservative lower-bound estimate.

        Args:
            X: Scaled feature matrix.

        Returns:
            Dictionary with keys:
              'final_proba'    — Final TBML probability ∈ [0, 1]
              'anomaly_score'  — Composite anomaly score A(x)
              'if_score'       — Isolation Forest score
              'ae_score'       — Autoencoder score
              'gated'          — Boolean mask of gated (screened-in) transactions
        """
        assert self.is_fitted, "Framework must be fitted before predicting."

        # Layer 2: Anomaly screening
        s_if, s_ae, a_x = self._compute_anomaly_scores(X)
        gated_mask       = a_x >= self.gate_threshold

        # Layer 3: Supervised classification on all transactions
        # (gated ones get the full ensemble; ungated get conservative proba)
        xgb_proba = self.xgb_model.predict_proba(X)
        rf_proba  = self.rf_model.predict_proba(X)
        final_proba = self.meta_learner.predict_proba_from_base([xgb_proba, rf_proba])

        # For ungated transactions, cap proba at anomaly score as upper bound
        final_proba[~gated_mask] = np.minimum(
            final_proba[~gated_mask],
            a_x[~gated_mask] * 0.5          # Conservative cap
        )

        return {
            "final_proba":   final_proba,
            "anomaly_score": a_x,
            "if_score":      s_if,
            "ae_score":      s_ae,
            "gated":         gated_mask,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary TBML prediction (0 = normal, 1 = TBML)."""
        results = self.predict_proba(X)
        threshold = self.config["supervised"]["classification_threshold"]
        return (results["final_proba"] >= threshold).astype(int)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run inference on a transaction DataFrame and return annotated results.

        Args:
            df: Transaction DataFrame (must include feature columns).

        Returns:
            DataFrame with appended prediction columns.
        """
        X = self._prepare_features(df, fit_scaler=False)
        results = self.predict_proba(X)
        threshold = self.config["supervised"]["classification_threshold"]

        out = df.copy()
        out["tbml_predicted_label"] = (results["final_proba"] >= threshold).astype(int)
        out["tbml_proba"]           = results["final_proba"].round(6)
        out["anomaly_score"]        = results["anomaly_score"].round(6)
        out["if_score"]             = results["if_score"].round(6)
        out["ae_score"]             = results["ae_score"].round(6)
        out["gated_flag"]           = results["gated"].astype(int)
        return out

    # ─── EVALUATION ──────────────────────────────────────────────────────

    def evaluate(self, X: np.ndarray, y_true: np.ndarray,
                 dataset_name: str = "Test") -> dict:
        """
        Evaluate framework performance against ground truth labels.

        Args:
            X:            Scaled feature matrix.
            y_true:       True binary labels.
            dataset_name: Label for logging (e.g., 'Test', 'Validation').

        Returns:
            Dictionary of evaluation metrics.
        """
        results = self.predict_proba(X)
        threshold = self.config["supervised"]["classification_threshold"]
        y_pred  = (results["final_proba"] >= threshold).astype(int)
        y_proba = results["final_proba"]

        return self.evaluator.compute_metrics(y_true, y_pred, y_proba,
                                              dataset_name=dataset_name)

    # ─── PERSISTENCE ─────────────────────────────────────────────────────

    def save(self, base_path: str = "outputs/models/") -> None:
        """Save all framework components to disk."""
        import joblib
        os.makedirs(base_path, exist_ok=True)
        self.iso_forest.save(os.path.join(base_path, "isolation_forest/"))
        self.autoencoder.save(os.path.join(base_path, "autoencoder/"))
        self.xgb_model.save(os.path.join(base_path, "xgboost/"))
        self.rf_model.save(os.path.join(base_path, "random_forest/"))
        self.meta_learner.save(os.path.join(base_path, "meta_learner/"))
        joblib.dump(self.scaler, os.path.join(base_path, "scaler.pkl"))
        joblib.dump(self.feature_cols, os.path.join(base_path, "feature_cols.pkl"))
        logger.info(f"Full framework saved to {base_path}")

    def load(self, base_path: str = "outputs/models/") -> "HybridTBMLFramework":
        """Load all framework components from disk."""
        import joblib
        self.iso_forest.load(os.path.join(base_path, "isolation_forest/"))
        self.autoencoder.load(os.path.join(base_path, "autoencoder/"))
        self.xgb_model.load(os.path.join(base_path, "xgboost/"))
        self.rf_model.load(os.path.join(base_path, "random_forest/"))
        self.meta_learner.load(os.path.join(base_path, "meta_learner/"))
        self.scaler      = joblib.load(os.path.join(base_path, "scaler.pkl"))
        self.feature_cols = joblib.load(os.path.join(base_path, "feature_cols.pkl"))
        self.is_fitted   = True
        logger.info(f"Framework loaded from {base_path}")
        return self
