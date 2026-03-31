"""
shap_explainer.py — SHAP XAI Layer
====================================
SHAP TreeExplainer for global and local interpretability of the
HML framework's XGBoost classifier decisions.

Provides:
  - Global feature importance (beeswarm & bar plots)
  - Local per-transaction explanation (waterfall plots)
  - Top-N SHAP feature attribution for STR narrative generation

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
Reference: Lundberg, S.M. & Lee, S.I. (2017). A unified approach to
           interpreting model predictions. NeurIPS 2017.
           doi:10.48550/arXiv.1705.07874
"""

import os
import numpy as np
import pandas as pd
import logging
from typing import Optional, List, Tuple, Dict

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Install with: pip install shap")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False


class TBMLSHAPExplainer:
    """
    SHAP-based Explainability Layer for the HML TBML Framework.

    Uses TreeExplainer for exact (polynomial-time) SHAP value computation
    on tree-based models (XGBoost, Random Forest).

    Attributes:
        xgb_explainer:    SHAP TreeExplainer for XGBoost model.
        shap_values:      Cached SHAP values for the test set.
        feature_names:    List of feature column names.
        top_n:            Number of top features for STR narratives.
    """

    def __init__(self, config: dict, feature_names: Optional[List[str]] = None):
        self.config        = config
        self.top_n         = config["explainability"]["shap"]["n_top_features"]
        self.output_path   = config["explainability"]["shap"]["output_path"]
        self.bg_samples    = config["explainability"]["shap"]["background_samples"]
        self.feature_names = feature_names or []
        self.xgb_explainer = None
        self.shap_values   = None

        os.makedirs(self.output_path, exist_ok=True)

    # ─── EXPLAINER SETUP ─────────────────────────────────────────────────

    def fit(self, xgb_model, X_background: np.ndarray) -> "TBMLSHAPExplainer":
        """
        Initialise SHAP TreeExplainer for the XGBoost model.

        Args:
            xgb_model:      Fitted XGBoostTBMLClassifier instance.
            X_background:   Background dataset for SHAP baseline computation
                            (random sample of N training observations).

        Returns:
            self.
        """
        if not SHAP_AVAILABLE:
            logger.error("SHAP library not available. Install shap >= 0.44.0")
            return self

        logger.info("Initialising SHAP TreeExplainer...")
        idx = np.random.choice(len(X_background),
                               min(self.bg_samples, len(X_background)),
                               replace=False)
        bg = X_background[idx]

        # TreeExplainer: exact SHAP values for tree-based models
        underlying_model = getattr(xgb_model, "model", xgb_model)
        self.xgb_explainer = shap.TreeExplainer(underlying_model,
                                                 data=bg,
                                                 feature_names=self.feature_names)
        logger.info("SHAP TreeExplainer ready.")
        return self

    # ─── GLOBAL FEATURE IMPORTANCE ───────────────────────────────────────

    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for all transactions in X.

        Args:
            X: Scaled feature matrix.

        Returns:
            np.ndarray of shape (n_samples, n_features) — SHAP values.
        """
        assert self.xgb_explainer is not None, "Call fit() before computing SHAP values."
        logger.info(f"Computing SHAP values for {len(X):,} transactions...")
        explanation      = self.xgb_explainer(X)
        self.shap_values = explanation.values
        self.base_value  = explanation.base_values
        logger.info("SHAP values computed.")
        return self.shap_values

    def global_feature_importance(self) -> pd.DataFrame:
        """
        Compute mean |SHAP| global feature importance ranking.

        Returns:
            DataFrame with columns [feature, mean_abs_shap, rank].
        """
        assert self.shap_values is not None, "Call compute_shap_values() first."
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        df = pd.DataFrame({
            "feature":       self.feature_names if self.feature_names else
                             [f"feature_{i}" for i in range(len(mean_abs))],
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        return df

    def plot_global_importance(self, save: bool = True) -> None:
        """Generate global SHAP beeswarm and bar importance plots."""
        if not SHAP_AVAILABLE or not MPL_AVAILABLE or self.shap_values is None:
            logger.warning("Cannot generate SHAP plots — missing libraries or values.")
            return

        # Bar plot
        fig, ax = plt.subplots(figsize=(10, 8))
        importance_df = self.global_feature_importance().head(20)
        ax.barh(importance_df["feature"][::-1],
                importance_df["mean_abs_shap"][::-1],
                color="#1A5276")
        ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
        ax.set_title("Global SHAP Feature Importance — TBML HML Framework\n"
                     "(Top 20 Features by Mean |SHAP|)", fontsize=13, fontweight="bold")
        ax.tick_params(axis="y", labelsize=9)
        plt.tight_layout()

        if save:
            path = os.path.join(self.output_path, "shap_global_bar.png")
            plt.savefig(path, dpi=300, bbox_inches="tight")
            logger.info(f"SHAP bar plot saved: {path}")
        plt.close()

    # ─── LOCAL (PER-TRANSACTION) EXPLANATION ─────────────────────────────

    def explain_transaction(self, txn_idx: int, X: np.ndarray,
                             txn_id: Optional[str] = None) -> dict:
        """
        Generate local SHAP explanation for a single flagged transaction.

        Returns the top-N contributing features (by |SHAP value|)
        along with their contribution direction and magnitude.

        Args:
            txn_idx: Index of the transaction in X.
            X:       Feature matrix.
            txn_id:  Optional transaction ID for labelling.

        Returns:
            Dictionary with keys:
              'txn_id'          — Transaction identifier
              'base_value'      — SHAP base value (expected model output)
              'prediction_value'— SHAP-attributed prediction
              'top_features'    — List of dicts with feature-level SHAP data
        """
        if self.shap_values is None:
            self.compute_shap_values(X)

        shap_row = self.shap_values[txn_idx]
        top_idx  = np.argsort(np.abs(shap_row))[::-1][:self.top_n]

        top_features = []
        for rank, fi in enumerate(top_idx, 1):
            fname = (self.feature_names[fi]
                     if self.feature_names and fi < len(self.feature_names)
                     else f"feature_{fi}")
            top_features.append({
                "rank":        rank,
                "feature":     fname,
                "shap_value":  round(float(shap_row[fi]), 6),
                "direction":   "increases_tbml_risk" if shap_row[fi] > 0 else "decreases_tbml_risk",
                "abs_shap":    round(float(abs(shap_row[fi])), 6),
                "feature_val": round(float(X[txn_idx, fi]), 4) if fi < X.shape[1] else None,
            })

        return {
            "txn_id":           txn_id or f"idx_{txn_idx}",
            "base_value":       round(float(self.base_value[txn_idx]), 6),
            "prediction_value": round(float(shap_row.sum()), 6),
            "top_features":     top_features,
        }

    def plot_transaction_waterfall(self, txn_idx: int, X: np.ndarray,
                                    txn_id: str = "", save: bool = True) -> None:
        """Generate SHAP waterfall plot for a single transaction."""
        if not SHAP_AVAILABLE or not MPL_AVAILABLE:
            return

        explanation = self.xgb_explainer(X[txn_idx:txn_idx+1])
        fig, ax = plt.subplots(figsize=(12, 6))
        shap.waterfall_plot(explanation[0], max_display=self.top_n, show=False)
        plt.title(f"SHAP Waterfall — Transaction {txn_id}", fontweight="bold")
        if save:
            path = os.path.join(self.output_path, f"waterfall_{txn_id}.png")
            plt.savefig(path, dpi=300, bbox_inches="tight")
            logger.info(f"Waterfall plot saved: {path}")
        plt.close()

    # ─── ABLATION STUDY SUPPORT ──────────────────────────────────────────

    def feature_group_importance(self) -> pd.DataFrame:
        """
        Aggregate SHAP importance by feature engineering module.

        Maps engineered features to their source module (CPDS, JRS, DCS,
        BDS, Network, Temporal) for ablation analysis.

        Returns:
            DataFrame with columns [module, total_mean_abs_shap, share_pct].
        """
        feature_groups = {
            "CPDS":    [f for f in self.feature_names if "cpds" in f],
            "JRS":     [f for f in self.feature_names if "jrs"  in f],
            "DCS":     [f for f in self.feature_names if "dcs"  in f],
            "BDS":     [f for f in self.feature_names if "bds"  in f],
            "Network": [f for f in self.feature_names if "net_" in f],
            "Temporal":[f for f in self.feature_names if "temp_" in f],
            "Raw":     [f for f in self.feature_names
                        if not any(pf in f for pf in ["cpds","jrs","dcs","bds","net_","temp_"])],
        }

        importance_df = self.global_feature_importance()
        importance_map = dict(zip(importance_df["feature"], importance_df["mean_abs_shap"]))
        total_importance = importance_df["mean_abs_shap"].sum()

        rows = []
        for grp, feats in feature_groups.items():
            grp_importance = sum(importance_map.get(f, 0.0) for f in feats)
            rows.append({
                "module":               grp,
                "n_features":           len(feats),
                "total_mean_abs_shap":  round(grp_importance, 4),
                "share_pct":            round(100 * grp_importance / total_importance, 2)
                                        if total_importance > 0 else 0.0,
            })

        return pd.DataFrame(rows).sort_values("total_mean_abs_shap", ascending=False)
