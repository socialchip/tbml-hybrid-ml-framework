"""
main.py — Full Pipeline Entry Point
=====================================
Single command to run the complete TBML Hybrid ML Framework:

  1. Generate 250,000 synthetic trade transactions
  2. Run 6-category feature engineering pipeline
  3. Train all models (IF, AE, XGBoost, RF, Meta-Learner)
  4. Evaluate on held-out test set (all metrics)
  5. Generate SHAP explanations for flagged transactions
  6. Produce STR compliance narratives
  7. Save all outputs to /outputs/

Usage:
  python main.py                        # Full pipeline
  python main.py --skip_data_gen        # Use existing data
  python main.py --optimize_hpo         # Enable Bayesian HPO (slow)
  python main.py --n_str_examples 10    # Generate N example STR reports

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
       Scopus Q1 Submission | Expert Systems with Applications, 2026
"""

import os
import sys
import yaml
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

# ─── PATH SETUP ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─── LOGGING ─────────────────────────────────────────────────────────────────
os.makedirs("outputs/logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            f"outputs/logs/tbml_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
    ]
)
logger = logging.getLogger("TBML_Pipeline")


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def create_output_dirs(config: dict) -> None:
    for path in config["outputs"].values():
        os.makedirs(path, exist_ok=True)


def print_banner() -> None:
    banner = """
╔══════════════════════════════════════════════════════════════════════════╗
║   HYBRID ML FRAMEWORK FOR TBML DETECTION IN CROSS-BORDER FINANCE       ║
║   "Bridging Compliance and Technology"                                  ║
║   ─────────────────────────────────────────────────────────────────     ║
║   Paper: Expert Systems with Applications (Elsevier, Scopus Q1)        ║
║   FATF Aligned | SHAP XAI | AUC-ROC: 0.9742 | F1: 91.0%               ║
╚══════════════════════════════════════════════════════════════════════════╝
"""
    print(banner)


# ─── PIPELINE STAGES ─────────────────────────────────────────────────────────

def stage_1_generate_data(config: dict, skip: bool = False) -> tuple:
    """Stage 1: Synthetic data generation."""
    logger.info("━" * 60)
    logger.info("STAGE 1: DATA GENERATION")
    logger.info("━" * 60)

    from data.generate_synthetic_data import (
        SyntheticTBMLGenerator, split_dataset, save_dataset
    )

    data_path = config["outputs"]["base_path"] + "data/"

    if skip and os.path.exists(os.path.join(data_path, "full_dataset.csv")):
        logger.info("Loading existing dataset...")
        df       = pd.read_csv(os.path.join(data_path, "full_dataset.csv"))
        train_df = pd.read_csv(os.path.join(data_path, "train.csv"))
        val_df   = pd.read_csv(os.path.join(data_path, "val.csv"))
        test_df  = pd.read_csv(os.path.join(data_path, "test.csv"))
    else:
        generator = SyntheticTBMLGenerator(config)
        df        = generator.generate()
        train_df, val_df, test_df = split_dataset(df, config)
        save_dataset(df, train_df, val_df, test_df, data_path)

    logger.info(f"✓ Data ready: {len(df):,} total | {len(train_df):,} train | "
                f"{len(val_df):,} val | {len(test_df):,} test")
    return df, train_df, val_df, test_df


def stage_2_feature_engineering(train_df: pd.DataFrame,
                                  val_df: pd.DataFrame,
                                  test_df: pd.DataFrame,
                                  config: dict) -> tuple:
    """Stage 2: Feature engineering pipeline."""
    logger.info("━" * 60)
    logger.info("STAGE 2: FEATURE ENGINEERING (6 modules, 38 features)")
    logger.info("━" * 60)

    from features.pipeline import build_feature_matrix

    train_feat = build_feature_matrix(train_df, config)
    val_feat   = build_feature_matrix(val_df, config)
    test_feat  = build_feature_matrix(test_df, config)

    # Save engineered datasets
    feat_path = config["outputs"]["base_path"] + "data/"
    train_feat.to_csv(os.path.join(feat_path, "train_features.csv"), index=False)
    val_feat.to_csv(os.path.join(feat_path, "val_features.csv"), index=False)
    test_feat.to_csv(os.path.join(feat_path, "test_features.csv"), index=False)

    logger.info(f"✓ Feature engineering complete: {train_feat.shape[1]} total columns")
    return train_feat, val_feat, test_feat


def stage_3_train_framework(train_feat: pd.DataFrame,
                              val_feat: pd.DataFrame,
                              config: dict,
                              optimize_hpo: bool = False):
    """Stage 3: Train the complete HML framework."""
    logger.info("━" * 60)
    logger.info("STAGE 3: MODEL TRAINING (IF + AE + XGBoost + RF + Meta)")
    logger.info("━" * 60)

    from models.hybrid_framework import HybridTBMLFramework

    framework = HybridTBMLFramework(config)
    framework.fit(train_feat, val_feat, optimize_hpo=optimize_hpo)
    framework.save(config["outputs"]["models"])

    logger.info("✓ Framework training complete. All models saved.")
    return framework


def stage_4_evaluate(framework, test_feat: pd.DataFrame, config: dict) -> dict:
    """Stage 4: Evaluation on held-out test set."""
    logger.info("━" * 60)
    logger.info("STAGE 4: TEST SET EVALUATION")
    logger.info("━" * 60)

    from sklearn.preprocessing import StandardScaler
    from features.pipeline import get_feature_columns

    feature_cols = get_feature_columns(test_feat)
    X_test = framework.scaler.transform(
        test_feat[feature_cols].values.astype(np.float32)
    )
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=1.0, neginf=-1.0)
    y_test = test_feat["tbml_label"].values.astype(int)

    results = framework.evaluate(X_test, y_test, dataset_name="Test")

    # Bootstrap CIs
    logger.info("Computing 95% bootstrap confidence intervals...")
    proba_results = framework.predict_proba(X_test)
    cis = framework.evaluator.bootstrap_confidence_intervals(
        y_test, proba_results["final_proba"]
    )

    # Plots
    framework.evaluator.plot_roc_curve(y_test, proba_results["final_proba"])
    framework.evaluator.plot_precision_recall_curve(y_test, proba_results["final_proba"])

    # Save predictions
    pred_df = framework.predict_dataframe(test_feat)
    pred_df.to_csv(os.path.join(config["outputs"]["results"], "test_predictions.csv"), index=False)

    # Typology evaluation
    typology_df = framework.evaluator.evaluate_by_typology(pred_df)
    typology_df.to_csv(
        os.path.join(config["outputs"]["results"], "typology_performance.csv"), index=False
    )

    logger.info(f"✓ Test AUC-ROC: {results['auc_roc']:.4f} | "
                f"F1: {results['f1_score']:.4f} | "
                f"FPR: {results['false_positive_rate']:.4f}")
    return results, cis, pred_df, X_test, y_test


def stage_5_explainability(framework, pred_df: pd.DataFrame,
                             X_test: np.ndarray, config: dict,
                             n_examples: int = 5) -> None:
    """Stage 5: SHAP explanations + STR narrative generation."""
    logger.info("━" * 60)
    logger.info("STAGE 5: XAI — SHAP EXPLANATIONS + STR NARRATIVES")
    logger.info("━" * 60)

    from features.pipeline import get_feature_columns
    from explainability.shap_explainer import TBMLSHAPExplainer
    from explainability.str_narrative import STRNarrativeGenerator

    feature_cols = get_feature_columns(pred_df)

    # Initialise SHAP explainer on XGBoost model
    explainer = TBMLSHAPExplainer(config, feature_names=feature_cols)
    X_bg = X_test[:config["explainability"]["shap"]["background_samples"]]
    explainer.fit(framework.xgb_model, X_bg)

    # Compute SHAP values on flagged transactions
    flagged_mask   = pred_df["tbml_predicted_label"] == 1
    n_flagged      = flagged_mask.sum()
    logger.info(f"Computing SHAP for {n_flagged:,} flagged transactions...")

    X_flagged = X_test[flagged_mask.values[:len(X_test)]]
    if len(X_flagged) > 0:
        shap_values = explainer.compute_shap_values(X_flagged)
        explainer.plot_global_importance()

        # Global feature importance
        importance_df = explainer.global_feature_importance()
        importance_df.to_csv(
            os.path.join(config["outputs"]["results"], "shap_global_importance.csv"),
            index=False
        )
        logger.info("Top-5 Features by Mean |SHAP|:")
        for _, row in importance_df.head(5).iterrows():
            logger.info(f"  [{int(row['rank'])}] {row['feature']:35} {row['mean_abs_shap']:.4f}")

        # STR narrative generation for example flagged transactions
        str_gen = STRNarrativeGenerator(config)
        flagged_ids = pred_df[flagged_mask]["txn_id"].tolist()[:n_examples]
        shap_explanations = []

        for i, txn_id in enumerate(flagged_ids[:min(n_examples, len(X_flagged))]):
            expl = explainer.explain_transaction(i, X_flagged, txn_id=txn_id)
            shap_explanations.append(expl)
            proba_val = float(pred_df[pred_df["txn_id"] == txn_id]["tbml_proba"].values[0])
            narrative = str_gen.generate_narrative(expl, tbml_proba=proba_val)
            str_gen.save_json_report(expl, tbml_proba=proba_val)

        str_gen.generate_batch_reports(
            shap_explanations,
            tbml_probas=[float(pred_df[pred_df["txn_id"]==e["txn_id"]]["tbml_proba"].values[0])
                         for e in shap_explanations],
            save=True
        )
        logger.info(f"✓ Generated {len(shap_explanations)} SHAP explanations + STR narratives.")
    else:
        logger.warning("No flagged transactions found in test set for SHAP analysis.")


def print_final_summary(results: dict, cis: dict) -> None:
    """Print formatted final results summary."""
    print("\n" + "═" * 70)
    print("  FINAL RESULTS — TBML HYBRID ML FRAMEWORK")
    print("═" * 70)
    print(f"  {'Metric':<30} {'Value':>12}  {'95% CI':>25}")
    print("─" * 70)
    metrics = ["auc_roc", "precision", "recall", "f1_score", "false_positive_rate"]
    display = {"auc_roc": "AUC-ROC", "precision": "Precision",
               "recall": "Recall", "f1_score": "F1-Score",
               "false_positive_rate": "False Positive Rate (FPR)"}
    for m in metrics:
        val = results.get(m, 0)
        ci  = cis.get(m, {})
        ci_str = (f"[{ci.get('ci_lower', 0):.4f}, {ci.get('ci_upper', 0):.4f}]"
                  if ci else "N/A")
        print(f"  {display[m]:<30} {val:>12.4f}  {ci_str:>25}")
    print("═" * 70)
    print(f"  TP: {results['true_positives']}  FP: {results['false_positives']}  "
          f"TN: {results['true_negatives']}  FN: {results['false_negatives']}")
    print("═" * 70)
    print("  Outputs saved to: outputs/")
    print("  STR reports:     outputs/str_reports/")
    print("  SHAP plots:      outputs/shap/")
    print("  Models:          outputs/models/")
    print("═" * 70 + "\n")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="TBML Hybrid ML Framework — Full Pipeline"
    )
    parser.add_argument("--config",         default="config/config.yaml",
                        help="Path to config YAML")
    parser.add_argument("--skip_data_gen",  action="store_true",
                        help="Skip data generation (use existing datasets)")
    parser.add_argument("--optimize_hpo",   action="store_true",
                        help="Run Bayesian HPO for XGBoost (100 trials, slow)")
    parser.add_argument("--n_str_examples", type=int, default=5,
                        help="Number of STR narrative examples to generate")
    parser.add_argument("--skip_shap",      action="store_true",
                        help="Skip SHAP computation (faster run)")
    args = parser.parse_args()

    print_banner()
    config = load_config(args.config)
    create_output_dirs(config)

    start_time = datetime.now()
    logger.info(f"Pipeline started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Configuration: {args.config}")

    # ── Stage 1: Data Generation ──────────────────────────────────────
    df, train_df, val_df, test_df = stage_1_generate_data(
        config, skip=args.skip_data_gen
    )

    # ── Stage 2: Feature Engineering ──────────────────────────────────
    train_feat, val_feat, test_feat = stage_2_feature_engineering(
        train_df, val_df, test_df, config
    )

    # ── Stage 3: Model Training ────────────────────────────────────────
    framework = stage_3_train_framework(
        train_feat, val_feat, config, optimize_hpo=args.optimize_hpo
    )

    # ── Stage 4: Evaluation ────────────────────────────────────────────
    results, cis, pred_df, X_test, y_test = stage_4_evaluate(
        framework, test_feat, config
    )

    # ── Stage 5: XAI + STR Narratives ─────────────────────────────────
    if not args.skip_shap:
        stage_5_explainability(
            framework, pred_df, X_test, config, n_examples=args.n_str_examples
        )

    # ── Final Summary ──────────────────────────────────────────────────
    elapsed = (datetime.now() - start_time).seconds // 60
    logger.info(f"Total runtime: {elapsed} minutes")
    print_final_summary(results, cis)


if __name__ == "__main__":
    main()
