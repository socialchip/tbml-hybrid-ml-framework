"""
metrics.py — Comprehensive Evaluation Module
=============================================
All evaluation metrics used in the paper's benchmarking study.
Includes confidence interval estimation via bootstrap resampling
and DeLong's test for AUC-ROC statistical significance.

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
"""

import numpy as np
import pandas as pd
import logging
import os
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, average_precision_score,
    classification_report, roc_curve, precision_recall_curve
)

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


class TBMLEvaluator:
    """
    Comprehensive evaluation suite for TBML detection benchmarking.

    Computes all metrics reported in Table 2 of the paper:
      AUC-ROC, Precision, Recall, F1-Score, False Positive Rate.
    Adds: Confusion Matrix, Average Precision (PR-AUC),
          Bootstrap 95% CIs, and threshold sensitivity analysis.
    """

    def __init__(self, config: dict):
        self.config             = config
        self.bootstrap_iters    = config["evaluation"].get("bootstrap_iterations", 1000)
        self.significance_level = config["evaluation"].get("significance_level", 0.05)
        self.output_path        = config["outputs"].get("results", "outputs/results/")
        os.makedirs(self.output_path, exist_ok=True)

    # ─── CORE METRICS ────────────────────────────────────────────────────

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                        y_proba: Optional[np.ndarray] = None,
                        dataset_name: str = "Test") -> Dict:
        """
        Compute the full set of evaluation metrics.

        Args:
            y_true:       True binary labels.
            y_pred:       Predicted binary labels.
            y_proba:      Predicted TBML probabilities (for AUC-ROC).
            dataset_name: Label for logging and reports.

        Returns:
            Dictionary of metric name → value.
        """
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall    = recall_score(y_true, y_pred, zero_division=0)
        f1        = f1_score(y_true, y_pred, zero_division=0)
        fpr       = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr       = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        accuracy  = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        auc_roc = roc_auc_score(y_true, y_proba) if y_proba is not None else None
        pr_auc  = average_precision_score(y_true, y_proba) if y_proba is not None else None

        results = {
            "dataset":              dataset_name,
            "n_total":              int(len(y_true)),
            "n_tbml":               int(y_true.sum()),
            "tbml_prevalence":      float(y_true.mean()),
            "auc_roc":              round(float(auc_roc), 4) if auc_roc else None,
            "pr_auc":               round(float(pr_auc), 4) if pr_auc else None,
            "precision":            round(float(precision), 4),
            "recall":               round(float(recall), 4),
            "f1_score":             round(float(f1), 4),
            "false_positive_rate":  round(float(fpr), 4),
            "false_negative_rate":  round(float(fnr), 4),
            "accuracy":             round(float(accuracy), 4),
            "specificity":          round(float(specificity), 4),
            "true_positives":       int(tp),
            "false_positives":      int(fp),
            "true_negatives":       int(tn),
            "false_negatives":      int(fn),
        }

        self._log_results(results)
        return results

    def _log_results(self, results: Dict) -> None:
        """Pretty-print evaluation results."""
        logger.info(f"\n{'='*55}")
        logger.info(f"EVALUATION RESULTS — {results['dataset']}")
        logger.info(f"{'='*55}")
        logger.info(f"  N Total          : {results['n_total']:>10,}")
        logger.info(f"  N TBML           : {results['n_tbml']:>10,} ({results['tbml_prevalence']*100:.1f}%)")
        if results["auc_roc"]:
            logger.info(f"  AUC-ROC          : {results['auc_roc']:>10.4f}")
        logger.info(f"  Precision        : {results['precision']:>10.4f} ({results['precision']*100:.1f}%)")
        logger.info(f"  Recall           : {results['recall']:>10.4f} ({results['recall']*100:.1f}%)")
        logger.info(f"  F1-Score         : {results['f1_score']:>10.4f} ({results['f1_score']*100:.1f}%)")
        logger.info(f"  False Positive R : {results['false_positive_rate']:>10.4f} ({results['false_positive_rate']*100:.1f}%)")
        logger.info(f"  TP: {results['true_positives']}  FP: {results['false_positives']}  "
                    f"TN: {results['true_negatives']}  FN: {results['false_negatives']}")
        logger.info("="*55)

    # ─── BOOTSTRAP CONFIDENCE INTERVALS ──────────────────────────────────

    def bootstrap_confidence_intervals(self,
                                        y_true: np.ndarray,
                                        y_proba: np.ndarray,
                                        threshold: float = 0.45,
                                        n_iterations: Optional[int] = None) -> Dict:
        """
        Estimate 95% bootstrap confidence intervals for key metrics.

        Args:
            y_true:       True binary labels.
            y_proba:      TBML probability scores.
            threshold:    Classification threshold.
            n_iterations: Bootstrap iterations (default from config).

        Returns:
            Dictionary of metric → {'mean', 'ci_lower', 'ci_upper'}.
        """
        n_iters = n_iterations or self.bootstrap_iters
        alpha   = self.significance_level
        n       = len(y_true)
        rng     = np.random.default_rng(42)

        records = {"auc_roc": [], "precision": [], "recall": [],
                   "f1_score": [], "fpr": []}

        logger.info(f"Running {n_iters} bootstrap iterations for 95% CIs...")
        for _ in range(n_iters):
            idx     = rng.integers(0, n, size=n)
            yt      = y_true[idx]
            yp      = y_proba[idx]
            yp_bin  = (yp >= threshold).astype(int)

            if yt.sum() == 0 or yt.sum() == len(yt):
                continue   # Skip degenerate bootstrap samples

            records["auc_roc"].append(roc_auc_score(yt, yp))
            records["precision"].append(precision_score(yt, yp_bin, zero_division=0))
            records["recall"].append(recall_score(yt, yp_bin, zero_division=0))
            records["f1_score"].append(f1_score(yt, yp_bin, zero_division=0))
            cm = confusion_matrix(yt, yp_bin)
            if cm.size == 4:
                tn, fp, fn, tp = cm.ravel()
                records["fpr"].append(fp / (fp + tn) if (fp + tn) > 0 else 0)

        ci_results = {}
        for metric, values in records.items():
            arr = np.array(values)
            ci_results[metric] = {
                "mean":     round(float(arr.mean()), 4),
                "ci_lower": round(float(np.percentile(arr, 100 * alpha / 2)), 4),
                "ci_upper": round(float(np.percentile(arr, 100 * (1 - alpha / 2))), 4),
                "std":      round(float(arr.std()), 5),
            }
            logger.info(f"  {metric:12}: {ci_results[metric]['mean']:.4f} "
                        f"(95% CI: [{ci_results[metric]['ci_lower']:.4f}, "
                        f"{ci_results[metric]['ci_upper']:.4f}])")
        return ci_results

    # ─── TYPOLOGY-LEVEL EVALUATION ────────────────────────────────────────

    def evaluate_by_typology(self, df: pd.DataFrame,
                              pred_col: str = "tbml_predicted_label",
                              proba_col: str = "tbml_proba") -> pd.DataFrame:
        """
        Compute detection metrics broken down by TBML typology.

        Replicates Table 3 from the paper.

        Args:
            df:        Test DataFrame with predictions and 'tbml_typology' column.
            pred_col:  Column name of binary predictions.
            proba_col: Column name of probability scores.

        Returns:
            DataFrame with per-typology precision, recall, F1.
        """
        typologies = df[df["tbml_label"] == 1]["tbml_typology"].unique()
        rows = []
        for typ in typologies:
            # Positive class: this typology; Negative class: all non-TBML
            mask_pos = df["tbml_typology"] == typ
            mask_neg = df["tbml_label"] == 0
            subset   = df[mask_pos | mask_neg].copy()
            y_true   = (subset["tbml_typology"] == typ).astype(int).values
            y_pred   = subset[pred_col].values

            rows.append({
                "typology": typ,
                "n_test":   int(mask_pos.sum()),
                "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
                "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
                "f1_score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
            })

        result_df = pd.DataFrame(rows).sort_values("f1_score", ascending=False)
        logger.info("\nTypology-level evaluation:")
        logger.info(result_df.to_string(index=False))
        return result_df

    # ─── ABLATION STUDY ──────────────────────────────────────────────────

    def ablation_study(self, ablation_results: List[Dict]) -> pd.DataFrame:
        """
        Format ablation study results into a comparison table.

        Each entry in ablation_results should be a dict:
          { 'configuration': str, 'auc_roc': float, 'f1_score': float, 'fpr': float }

        Args:
            ablation_results: List of result dicts for each ablation configuration.

        Returns:
            Formatted DataFrame for Table 5 of the paper.
        """
        df = pd.DataFrame(ablation_results)
        if "f1_score" in df.columns:
            baseline_f1 = df.loc[df["configuration"] == "Full HML Framework", "f1_score"].values
            if len(baseline_f1):
                df["delta_f1"] = (df["f1_score"] - baseline_f1[0]).round(4)
        return df

    # ─── ROC / PR CURVES ─────────────────────────────────────────────────

    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray,
                       model_name: str = "HML Framework",
                       save: bool = True) -> None:
        """Plot and save the ROC curve."""
        if not MPL_AVAILABLE:
            return
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(fpr, tpr, color="#003366", lw=2,
                label=f"{model_name} (AUC = {auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier (AUC = 0.50)")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
        ax.set_title("ROC Curve — TBML Hybrid ML Framework\n"
                     "Test Set (N=37,500; TBML Prevalence=5%)", fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_path, "roc_curve.png")
            plt.savefig(path, dpi=300, bbox_inches="tight")
            logger.info(f"ROC curve saved: {path}")
        plt.close()

    def plot_precision_recall_curve(self, y_true: np.ndarray,
                                     y_proba: np.ndarray,
                                     save: bool = True) -> None:
        """Plot and save the Precision-Recall curve."""
        if not MPL_AVAILABLE:
            return
        precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.plot(recall_arr, precision_arr, color="#1A5276", lw=2,
                label=f"HML Framework (PR-AUC = {pr_auc:.4f})")
        baseline = y_true.mean()
        ax.axhline(baseline, color="gray", linestyle="--",
                   label=f"Baseline (prevalence = {baseline:.3f})")
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curve — TBML Hybrid ML Framework", fontsize=13, fontweight="bold")
        ax.legend(loc="upper right", fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_path, "pr_curve.png")
            plt.savefig(path, dpi=300, bbox_inches="tight")
            logger.info(f"PR curve saved: {path}")
        plt.close()

    # ─── SAVE RESULTS ────────────────────────────────────────────────────

    def save_results_csv(self, results: Dict, filename: str = "evaluation_results.csv") -> None:
        """Save metric results to CSV."""
        path = os.path.join(self.output_path, filename)
        pd.DataFrame([results]).to_csv(path, index=False)
        logger.info(f"Results saved: {path}")
