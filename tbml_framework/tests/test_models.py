"""
test_models.py
==============
Unit tests for all ML model components:
  - Isolation Forest Detector
  - Autoencoder Anomaly Detector (sklearn fallback)
  - XGBoost / RF Classifiers
  - Stacking Meta-Learner
  - Evaluation Metrics

Run with:
    pytest tests/test_models.py -v
    pytest tests/test_models.py -v --cov=models
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.isolation_forest_model import IsolationForestDetector
from models.supervised_models import (
    XGBoostTBMLClassifier,
    RandomForestTBMLClassifier,
    apply_smote_enn,
)
from models.meta_learner import StackingMetaLearner
from evaluation.metrics import TBMLEvaluator


# ─── FIXTURES ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def base_config():
    return {
        "anomaly_detection": {
            "isolation_forest": {
                "n_estimators": 50,         # Small for fast tests
                "contamination": 0.05,
                "max_samples": 100,
                "random_state": 42,
                "n_jobs": 1,
            },
            "autoencoder": {
                "encoder_layers": [20, 10, 5],
                "decoder_layers": [5, 10, 20],
                "activation": "relu",
                "batch_normalization": False,
                "learning_rate": 0.001,
                "batch_size": 32,
                "epochs": 3,
                "early_stopping_patience": 2,
                "reconstruction_threshold_percentile": 95,
                "random_state": 42,
            },
            "isolation_forest_weight": 0.5,
            "autoencoder_weight": 0.5,
            "gate_threshold": 0.5,
        },
        "supervised": {
            "resampling": {
                "method": "smote_enn",
                "target_ratio": 0.25,
                "random_state": 42,
            },
            "xgboost": {
                "n_estimators": 30,
                "max_depth": 4,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": 18.0,
                "min_child_weight": 3,
                "reg_alpha": 0.1,
                "reg_lambda": 1.0,
            },
            "random_forest": {
                "n_estimators": 30,
                "max_depth": 5,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "max_features": "sqrt",
                "class_weight": "balanced",
            },
            "meta_learner": {
                "cv_folds": 3,
                "max_iter": 200,
                "random_state": 42,
            },
            "hyperparameter_optimization": {"enabled": False, "n_trials": 5},
            "classification_threshold": 0.45,
        },
        "evaluation": {
            "metrics": ["auc_roc", "f1_score"],
            "bootstrap_iterations": 50,
            "significance_level": 0.05,
        },
        "outputs": {
            "base_path": "outputs/",
            "results":   "outputs/test_results/",
            "plots":     "outputs/test_plots/",
        },
    }


@pytest.fixture(scope="module")
def synthetic_xy():
    """Generate a small synthetic classification dataset (500 samples, 5% TBML)."""
    rng = np.random.default_rng(42)
    n   = 500
    n_features = 20

    X_normal = rng.standard_normal((int(n * 0.95), n_features))
    # TBML cluster: offset mean and increased variance
    X_tbml   = rng.standard_normal((int(n * 0.05), n_features)) * 1.8 + 2.5

    X = np.vstack([X_normal, X_tbml]).astype(np.float32)
    y = np.array([0] * len(X_normal) + [1] * len(X_tbml))

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


@pytest.fixture(scope="module")
def train_test_split_xy(synthetic_xy):
    X, y = synthetic_xy
    n_train = int(0.7 * len(X))
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


# ─── ISOLATION FOREST TESTS ───────────────────────────────────────────────────

class TestIsolationForest:
    def test_fit_without_error(self, synthetic_xy, base_config):
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        assert det.is_fitted

    def test_anomaly_scores_shape(self, synthetic_xy, base_config):
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        scores = det.anomaly_scores(X)
        assert scores.shape == (len(X),), "Anomaly score shape mismatch"

    def test_anomaly_scores_bounded(self, synthetic_xy, base_config):
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        scores = det.anomaly_scores(X)
        assert (scores >= 0).all() and (scores <= 1).all(), \
            "Anomaly scores must be in [0, 1]"

    def test_predict_returns_binary(self, synthetic_xy, base_config):
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        preds = det.predict(X)
        assert set(preds).issubset({0, 1}), "Predictions must be binary"

    def test_predict_shape(self, synthetic_xy, base_config):
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        preds = det.predict(X)
        assert preds.shape == (len(X),)

    def test_not_fitted_raises(self, base_config):
        det = IsolationForestDetector(base_config)
        X   = np.random.randn(10, 5).astype(np.float32)
        with pytest.raises(AssertionError):
            det.anomaly_scores(X)

    def test_contamination_rate_approximate(self, synthetic_xy, base_config):
        """Contamination=0.05 should flag ~5% of samples as anomalous."""
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        preds = det.predict(X)
        anomaly_rate = preds.mean()
        assert 0.02 < anomaly_rate < 0.15, \
            f"Anomaly rate {anomaly_rate:.3f} far from contamination=0.05"

    def test_save_load_roundtrip(self, synthetic_xy, base_config, tmp_path):
        X, _ = synthetic_xy
        det  = IsolationForestDetector(base_config)
        det.fit(X)
        scores_before = det.anomaly_scores(X)
        det.save(str(tmp_path))
        det2 = IsolationForestDetector(base_config)
        det2.load(str(tmp_path))
        scores_after = det2.anomaly_scores(X)
        np.testing.assert_array_almost_equal(scores_before, scores_after, decimal=5)


# ─── XGBOOST CLASSIFIER TESTS ─────────────────────────────────────────────────

class TestXGBoostClassifier:
    def test_fit_without_error(self, train_test_split_xy, base_config):
        X_tr, y_tr, _, _ = train_test_split_xy
        clf = XGBoostTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        assert clf.is_fitted

    def test_predict_proba_shape(self, train_test_split_xy, base_config):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = XGBoostTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (len(X_te),)

    def test_predict_proba_bounded(self, train_test_split_xy, base_config):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = XGBoostTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert (proba >= 0).all() and (proba <= 1).all(), \
            "Probabilities must be in [0, 1]"

    def test_predict_returns_binary(self, train_test_split_xy, base_config):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = XGBoostTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert set(preds).issubset({0, 1})

    def test_threshold_applied_correctly(self, train_test_split_xy, base_config):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = XGBoostTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        preds = clf.predict(X_te)
        expected = (proba >= clf.threshold).astype(int)
        np.testing.assert_array_equal(preds, expected)

    def test_save_load_roundtrip(self, train_test_split_xy, base_config, tmp_path):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = XGBoostTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        proba_before = clf.predict_proba(X_te)
        clf.save(str(tmp_path))
        clf2 = XGBoostTBMLClassifier(base_config)
        clf2.load(str(tmp_path))
        proba_after = clf2.predict_proba(X_te)
        np.testing.assert_array_almost_equal(proba_before, proba_after, decimal=5)


# ─── RANDOM FOREST TESTS ──────────────────────────────────────────────────────

class TestRandomForestClassifier:
    def test_fit_without_error(self, train_test_split_xy, base_config):
        X_tr, y_tr, _, _ = train_test_split_xy
        clf = RandomForestTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        assert clf.is_fitted

    def test_predict_proba_bounded(self, train_test_split_xy, base_config):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = RandomForestTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_predict_binary(self, train_test_split_xy, base_config):
        X_tr, y_tr, X_te, _ = train_test_split_xy
        clf = RandomForestTBMLClassifier(base_config)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert set(preds).issubset({0, 1})


# ─── META-LEARNER TESTS ───────────────────────────────────────────────────────

class TestMetaLearner:
    def test_fit_on_synthetic_oof(self, base_config):
        rng  = np.random.default_rng(42)
        n    = 200
        oof1 = rng.random(n)
        oof2 = rng.random(n)
        y    = rng.choice([0, 1], n, p=[0.95, 0.05])

        ml = StackingMetaLearner(base_config)
        oof_meta = np.column_stack([oof1, oof2])
        ml.fit(oof_meta, y)
        assert ml.is_fitted

    def test_predict_proba_from_base_shape(self, base_config):
        rng  = np.random.default_rng(42)
        n    = 100
        oof1 = rng.random(200); oof2 = rng.random(200)
        y    = rng.choice([0, 1], 200, p=[0.95, 0.05])

        ml = StackingMetaLearner(base_config)
        ml.fit(np.column_stack([oof1, oof2]), y)

        p1   = rng.random(n)
        p2   = rng.random(n)
        proba = ml.predict_proba_from_base([p1, p2])
        assert proba.shape == (n,)

    def test_predict_proba_bounded(self, base_config):
        rng  = np.random.default_rng(1)
        oof  = np.column_stack([rng.random(200), rng.random(200)])
        y    = rng.choice([0, 1], 200, p=[0.95, 0.05])

        ml   = StackingMetaLearner(base_config)
        ml.fit(oof, y)
        proba = ml.predict_proba_from_base([rng.random(50), rng.random(50)])
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_threshold_sensitivity_analysis(self, base_config):
        rng   = np.random.default_rng(7)
        oof   = np.column_stack([rng.random(300), rng.random(300)])
        y_tr  = rng.choice([0, 1], 300, p=[0.95, 0.05])
        y_val = rng.choice([0, 1], 100, p=[0.95, 0.05])

        ml = StackingMetaLearner(base_config)
        ml.fit(oof, y_tr)

        results = ml.threshold_sensitivity_analysis(
            [rng.random(100), rng.random(100)],
            y_val,
            thresholds=np.array([0.3, 0.4, 0.5, 0.6])
        )
        assert len(results) == 4
        for thresh, metrics in results.items():
            assert "f1"        in metrics
            assert "precision" in metrics
            assert "recall"    in metrics


# ─── EVALUATION METRICS TESTS ─────────────────────────────────────────────────

class TestEvaluationMetrics:
    def test_compute_metrics_returns_required_keys(self, base_config):
        os.makedirs("outputs/test_results/", exist_ok=True)
        evaluator = TBMLEvaluator(base_config)
        y_true = np.array([0]*95 + [1]*5)
        y_pred = np.array([0]*93 + [1]*2 + [1]*4 + [0]*1)
        y_prob = np.random.rand(100)
        results = evaluator.compute_metrics(y_true, y_pred, y_prob)
        required_keys = [
            "auc_roc", "precision", "recall", "f1_score",
            "false_positive_rate", "true_positives", "false_positives",
            "true_negatives", "false_negatives"
        ]
        for key in required_keys:
            assert key in results, f"Missing metric: {key}"

    def test_metrics_in_valid_range(self, base_config):
        os.makedirs("outputs/test_results/", exist_ok=True)
        evaluator = TBMLEvaluator(base_config)
        y_true = np.array([0]*190 + [1]*10)
        y_pred = np.array([0]*185 + [1]*5 + [1]*8 + [0]*2)
        y_prob = np.random.rand(200)
        results = evaluator.compute_metrics(y_true, y_pred, y_prob)
        for metric in ["precision", "recall", "f1_score", "false_positive_rate"]:
            val = results[metric]
            assert 0.0 <= val <= 1.0, f"{metric} = {val} is out of [0, 1]"

    def test_perfect_classifier_metrics(self, base_config):
        os.makedirs("outputs/test_results/", exist_ok=True)
        evaluator = TBMLEvaluator(base_config)
        y_true = np.array([0]*95 + [1]*5)
        y_pred = y_true.copy()
        y_prob = y_true.astype(float)
        results = evaluator.compute_metrics(y_true, y_pred, y_prob)
        assert results["precision"]         == 1.0
        assert results["recall"]            == 1.0
        assert results["f1_score"]          == 1.0
        assert results["false_positive_rate"] == 0.0
        assert results["auc_roc"]           == 1.0

    def test_random_classifier_auc_near_half(self, base_config):
        os.makedirs("outputs/test_results/", exist_ok=True)
        evaluator = TBMLEvaluator(base_config)
        rng    = np.random.default_rng(42)
        y_true = rng.choice([0, 1], 1000, p=[0.95, 0.05])
        y_prob = rng.random(1000)
        y_pred = (y_prob >= 0.5).astype(int)
        results = evaluator.compute_metrics(y_true, y_pred, y_prob)
        assert 0.35 < results["auc_roc"] < 0.65, \
            f"Random classifier AUC should be ~0.5, got {results['auc_roc']}"

    def test_confusion_matrix_counts_consistent(self, base_config):
        os.makedirs("outputs/test_results/", exist_ok=True)
        evaluator = TBMLEvaluator(base_config)
        y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
        y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 1])
        results = evaluator.compute_metrics(y_true, y_pred)
        total = (results["true_positives"] + results["false_positives"] +
                 results["true_negatives"] + results["false_negatives"])
        assert total == len(y_true), "TP+FP+TN+FN must equal total samples"
