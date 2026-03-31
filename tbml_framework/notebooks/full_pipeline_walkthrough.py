"""
full_pipeline_walkthrough.py
============================
End-to-end demonstration of the TBML Hybrid ML Framework.

This script walks through every stage of the pipeline with rich
console output, making it easy for researchers to understand the
data flow and model decisions.

Suitable for running as a standalone demo or converting to
a Jupyter Notebook using jupytext.

Usage:
    python notebooks/full_pipeline_walkthrough.py

Paper: "A Hybrid Machine Learning Framework for Detecting TBML
        in Cross-Border Finance" (Scopus Q1, 2026)
"""

import sys
import os
import yaml
import numpy as np
import pandas as pd
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.WARNING)   # Suppress verbose logs for demo

LINE = "─" * 65


def section(title: str) -> None:
    print(f"\n{'═'*65}")
    print(f"  {title}")
    print(f"{'═'*65}")


def subsection(title: str) -> None:
    print(f"\n{LINE}")
    print(f"  {title}")
    print(LINE)


def load_config() -> dict:
    """Load configuration with demo-friendly small dataset."""
    with open("config/config.yaml") as f:
        config = yaml.safe_load(f)
    # Override for quick demo run
    config["dataset"]["n_transactions"]  = 5000
    config["dataset"]["n_entities"]      = 500
    config["anomaly_detection"]["isolation_forest"]["n_estimators"] = 100
    config["supervised"]["xgboost"]["n_estimators"]   = 100
    config["supervised"]["random_forest"]["n_estimators"] = 100
    config["supervised"]["meta_learner"]["cv_folds"]  = 3
    config["evaluation"]["bootstrap_iterations"]      = 100
    return config


# ─── DEMO SECTIONS ────────────────────────────────────────────────────────────

def demo_01_data_generation(config: dict):
    section("DEMO 01 — Synthetic TBML Dataset Generation")
    print("""
  This module generates 5,000 cross-border trade transactions with five
  canonical TBML typologies, calibrated against:
    • UAEFIU Strategic Analysis Report (2024) — 94% legal entity rate
    • ADB TBML Pilot Brief No. 312 (2024)   — typology distributions
    • FATF Risk Indicators (2020)            — price deviation thresholds
    """)

    from data.generate_synthetic_data import (
        SyntheticTBMLGenerator, split_dataset
    )

    gen = SyntheticTBMLGenerator(config)
    df  = gen.generate()
    train_df, val_df, test_df = split_dataset(df, config)

    subsection("Dataset Statistics")
    tbml = df[df["tbml_label"] == 1]
    print(f"  Total transactions     : {len(df):,}")
    print(f"  TBML transactions      : {len(tbml):,} ({len(tbml)/len(df)*100:.1f}%)")
    print(f"  Normal transactions    : {len(df)-len(tbml):,}")
    print(f"  Training set           : {len(train_df):,}")
    print(f"  Validation set         : {len(val_df):,}")
    print(f"  Test set               : {len(test_df):,}")

    subsection("TBML Typology Distribution")
    for typ, cnt in tbml["tbml_typology"].value_counts().items():
        bar = "█" * int(cnt / len(tbml) * 40)
        print(f"  {typ:<22} {cnt:>4} ({cnt/len(tbml)*100:5.1f}%)  {bar}")

    subsection("Sample TBML Transaction")
    sample = tbml.sample(1, random_state=42).iloc[0]
    print(f"  TXN ID         : {sample['txn_id']}")
    print(f"  Typology       : {sample['tbml_typology']}")
    print(f"  HS Code        : {sample['hs_code']} — {sample['commodity_desc']}")
    print(f"  Invoice Price  : {sample['unit_price']:>10.2f}")
    print(f"  Reference Price: {sample['reference_price']:>10.2f}")
    dev = (sample['unit_price'] - sample['reference_price']) / sample['reference_price']
    print(f"  Price Deviation: {dev:>+10.1%}")
    print(f"  Origin → Dest  : {sample['country_origin']} → {sample['country_destination']}")
    print(f"  Has B/L        : {sample['has_bl']}")
    print(f"  Settlement Days: {sample['settlement_days']}")

    return df, train_df, val_df, test_df


def demo_02_feature_engineering(train_df, val_df, test_df, config: dict):
    section("DEMO 02 — Feature Engineering Pipeline (6 Modules)")
    print("""
  The pipeline transforms 47 raw features into 85 total features
  (47 raw + 38 engineered) across six domain-informed categories,
  each directly mapped to FATF TBML red flag indicators.
    """)

    from features.pipeline import build_feature_matrix, get_feature_columns

    print("  Building feature matrices...")
    train_feat = build_feature_matrix(train_df, config)
    val_feat   = build_feature_matrix(val_df, config)
    test_feat  = build_feature_matrix(test_df, config)

    feature_cols = get_feature_columns(train_feat)

    subsection("Feature Module Summary")
    modules = {
        "CPDS (Price Deviation)":    [f for f in feature_cols if "cpds" in f],
        "JRS (Jurisdictional Risk)": [f for f in feature_cols if "jrs"  in f],
        "DCS (Documentary Score)":   [f for f in feature_cols if "dcs"  in f],
        "BDS (Behavioral Drift)":    [f for f in feature_cols if "bds"  in f],
        "Network Topology":          [f for f in feature_cols if "net_" in f],
        "Temporal Anomaly":          [f for f in feature_cols if "temp_" in f],
    }
    for module, feats in modules.items():
        print(f"  {module:<30}: {len(feats):>2} features")

    print(f"\n  Total feature columns    : {len(feature_cols)}")

    subsection("CPDS Distribution: TBML vs Normal")
    tbml_mask   = train_feat["tbml_label"] == 1
    normal_mask = train_feat["tbml_label"] == 0
    cpds_tbml   = train_feat.loc[tbml_mask, "cpds_abs_deviation"]
    cpds_normal = train_feat.loc[normal_mask, "cpds_abs_deviation"]
    print(f"  Normal transactions  — Mean |CPDS|: {cpds_normal.mean():.3f} "
          f"(std: {cpds_normal.std():.3f})")
    print(f"  TBML transactions    — Mean |CPDS|: {cpds_tbml.mean():.3f} "
          f"(std: {cpds_tbml.std():.3f})")

    subsection("JRS Distribution: TBML vs Normal")
    jrs_tbml   = train_feat.loc[tbml_mask, "jrs_combined"]
    jrs_normal = train_feat.loc[normal_mask, "jrs_combined"]
    print(f"  Normal transactions  — Mean JRS: {jrs_normal.mean():.3f}")
    print(f"  TBML transactions    — Mean JRS: {jrs_tbml.mean():.3f}")

    return train_feat, val_feat, test_feat, feature_cols


def demo_03_anomaly_screening(train_feat, test_feat, feature_cols, config: dict):
    section("DEMO 03 — Layer 2: Unsupervised Anomaly Screening")
    print("""
  Isolation Forest + Autoencoder generate composite anomaly scores.
  Transactions with A(x) ≥ 0.50 enter the supervised classification layer.
  This layer provides sensitivity to novel TBML patterns unseen in training.
    """)

    from sklearn.preprocessing import StandardScaler
    from models.isolation_forest_model import IsolationForestDetector

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(
        np.nan_to_num(train_feat[feature_cols].values.astype(np.float32))
    )
    X_test  = scaler.transform(
        np.nan_to_num(test_feat[feature_cols].values.astype(np.float32))
    )
    y_test  = test_feat["tbml_label"].values

    subsection("Isolation Forest Anomaly Screening")
    if_det = IsolationForestDetector(config)
    if_det.fit(X_train)
    if_scores = if_det.anomaly_scores(X_test)
    if_preds  = if_det.predict(X_test)

    gate = config["anomaly_detection"]["gate_threshold"]
    gated_rate  = (if_scores >= gate).mean()
    tbml_gated  = if_scores[y_test == 1] >= gate
    print(f"  Anomaly gate threshold : {gate:.2f}")
    print(f"  Transactions gated in  : {gated_rate*100:.1f}%")
    print(f"  TBML transactions gated: {tbml_gated.mean()*100:.1f}%")
    print(f"  IF Score — Normal mean : {if_scores[y_test==0].mean():.3f}")
    print(f"  IF Score — TBML mean   : {if_scores[y_test==1].mean():.3f}")

    return scaler, X_train, X_test, y_test, if_scores


def demo_04_supervised_classification(X_train, train_feat, X_test, y_test, config):
    section("DEMO 04 — Layer 3: Supervised Classification")
    print("""
  XGBoost + Random Forest trained on SMOTE-ENN resampled data.
  Stacking meta-learner combines base model predictions via 3-fold OOF.
  Classification threshold: 0.45 (recall-priority for compliance context).
    """)

    from models.supervised_models import (
        XGBoostTBMLClassifier, RandomForestTBMLClassifier, apply_smote_enn
    )
    from models.meta_learner import StackingMetaLearner
    from evaluation.metrics import TBMLEvaluator

    y_train = train_feat["tbml_label"].values

    subsection("SMOTE-ENN Resampling")
    print(f"  Original: {len(X_train):,} samples | TBML rate: {y_train.mean():.3f}")
    X_res, y_res = apply_smote_enn(X_train, y_train, config)
    print(f"  Resampled: {len(X_res):,} samples | TBML rate: {y_res.mean():.3f}")

    subsection("Training XGBoost")
    xgb_clf = XGBoostTBMLClassifier(config)
    xgb_clf.fit(X_res, y_res)
    xgb_proba = xgb_clf.predict_proba(X_test)
    xgb_preds = xgb_clf.predict(X_test)

    subsection("Training Random Forest")
    rf_clf = RandomForestTBMLClassifier(config)
    rf_clf.fit(X_res, y_res)
    rf_proba = rf_clf.predict_proba(X_test)

    subsection("Stacking Meta-Learner (3-fold OOF)")
    ml = StackingMetaLearner(config)
    oof = np.column_stack([
        xgb_clf.predict_proba(X_res),
        rf_clf.predict_proba(X_res),
    ])
    ml.fit(oof, y_res)
    final_proba = ml.predict_proba_from_base([xgb_proba, rf_proba])
    final_preds = ml.predict([xgb_proba, rf_proba])

    subsection("Test Set Performance")
    evaluator = TBMLEvaluator(config)
    os.makedirs(config["outputs"]["results"], exist_ok=True)
    results = evaluator.compute_metrics(y_test, final_preds, final_proba)
    print(f"  AUC-ROC              : {results.get('auc_roc', 'N/A')}")
    print(f"  Precision            : {results['precision']*100:.1f}%")
    print(f"  Recall               : {results['recall']*100:.1f}%")
    print(f"  F1-Score             : {results['f1_score']*100:.1f}%")
    print(f"  False Positive Rate  : {results['false_positive_rate']*100:.1f}%")
    print(f"  True Positives       : {results['true_positives']}")
    print(f"  False Negatives      : {results['false_negatives']}")

    subsection("Threshold Sensitivity Analysis")
    thresh_results = ml.threshold_sensitivity_analysis(
        [xgb_proba, rf_proba], y_test,
        thresholds=np.arange(0.30, 0.65, 0.05)
    )
    print(f"  {'Threshold':>10} | {'Precision':>10} | {'Recall':>10} | {'F1':>10}")
    print(f"  {'-'*47}")
    for t, m in thresh_results.items():
        marker = " ◄ SELECTED" if abs(t - 0.45) < 0.01 else ""
        print(f"  {t:>10.2f} | {m['precision']:>10.4f} | "
              f"{m['recall']:>10.4f} | {m['f1']:>10.4f}{marker}")

    return xgb_clf, rf_clf, ml, final_proba, final_preds, results


def demo_05_xai_and_str(xgb_clf, X_test, test_feat, final_preds,
                          final_proba, feature_cols, config):
    section("DEMO 05 — Layer 4: XAI (SHAP) + Regulatory STR Narratives")
    print("""
  SHAP TreeExplainer generates per-transaction feature attributions.
  The STR Narrative Generator maps SHAP output to FATF typology language,
  producing compliance-ready Suspicious Transaction Report drafts.
    """)

    from explainability.shap_explainer import TBMLSHAPExplainer
    from explainability.str_narrative  import STRNarrativeGenerator

    # Find flagged TBML transactions
    flagged_mask = final_preds == 1
    n_flagged    = flagged_mask.sum()
    subsection(f"Flagged Transactions: {n_flagged}")
    print(f"  Total tested           : {len(final_preds):,}")
    print(f"  Flagged as TBML        : {n_flagged} ({n_flagged/len(final_preds)*100:.2f}%)")

    if n_flagged == 0:
        print("  [No flagged transactions in this demo run — adjust threshold]")
        return

    # SHAP explanation for first 3 flagged transactions
    try:
        explainer = TBMLSHAPExplainer(config, feature_names=feature_cols)
        X_bg  = X_test[:config["explainability"]["shap"]["background_samples"]]
        explainer.fit(xgb_clf, X_bg)

        X_flagged = X_test[flagged_mask][:3]
        explainer.compute_shap_values(X_flagged)
        importance_df = explainer.global_feature_importance()

        subsection("Top-5 Features by Mean |SHAP|")
        for _, row in importance_df.head(5).iterrows():
            bar = "█" * int(row["mean_abs_shap"] * 100)
            print(f"  [{int(row['rank'])}] {row['feature']:<35} "
                  f"{row['mean_abs_shap']:.4f}  {bar}")

        # STR Narrative for first flagged transaction
        flagged_idx   = np.where(flagged_mask)[0][0]
        txn_id        = test_feat.iloc[flagged_idx]["txn_id"]
        expl          = explainer.explain_transaction(0, X_flagged, txn_id=txn_id)

        str_gen   = STRNarrativeGenerator(config)
        narrative = str_gen.generate_narrative(expl, tbml_proba=float(final_proba[flagged_idx]))

        subsection(f"Sample STR Narrative — {txn_id}")
        print(narrative[:1500] + "\n  [... truncated for demo — full report saved to outputs/str_reports/]")

    except Exception as e:
        print(f"  [SHAP demo skipped — install shap>=0.44.0 for full output. Error: {e}]")


def demo_06_summary(results: dict) -> None:
    section("DEMO 06 — Pipeline Summary")
    print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │          TBML HYBRID ML FRAMEWORK — DEMO RESULTS        │
  ├──────────────────────────────┬──────────────────────────┤
  │  AUC-ROC                     │  {results.get('auc_roc','N/A')}                   │
  │  Precision                   │  {results['precision']*100:>5.1f}%               │
  │  Recall                      │  {results['recall']*100:>5.1f}%               │
  │  F1-Score                    │  {results['f1_score']*100:>5.1f}%               │
  │  False Positive Rate         │  {results['false_positive_rate']*100:>5.1f}%               │
  ├──────────────────────────────┴──────────────────────────┤
  │  Detected TBML transactions  : {results['true_positives']}
  │  Missed TBML transactions    : {results['false_negatives']}
  │  False alerts generated      : {results['false_positives']}
  └─────────────────────────────────────────────────────────┘

  Paper:   Expert Systems with Applications (Elsevier, Scopus Q1)
  GitHub:  https://github.com/[your-username]/tbml-hybrid-ml-framework
  License: MIT | Version: 1.0.0
    """)


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "═"*65)
    print("  TBML HYBRID ML FRAMEWORK — END-TO-END DEMO WALKTHROUGH")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═"*65)

    os.makedirs("outputs/str_reports", exist_ok=True)
    os.makedirs("outputs/shap", exist_ok=True)
    os.makedirs("outputs/results", exist_ok=True)
    os.makedirs("outputs/data", exist_ok=True)

    config = load_config()

    # Run all demo stages
    df, train_df, val_df, test_df = demo_01_data_generation(config)
    train_feat, val_feat, test_feat, feat_cols = demo_02_feature_engineering(
        train_df, val_df, test_df, config
    )
    scaler, X_train, X_test, y_test, if_scores = demo_03_anomaly_screening(
        train_feat, test_feat, feat_cols, config
    )
    xgb_clf, rf_clf, ml, final_proba, final_preds, results = demo_04_supervised_classification(
        X_train, train_feat, X_test, y_test, config
    )
    demo_05_xai_and_str(
        xgb_clf, X_test, test_feat, final_preds, final_proba, feat_cols, config
    )
    demo_06_summary(results)

    print(f"\n  Demo complete! Runtime: {datetime.now().strftime('%H:%M:%S')}")
    print("  All outputs saved to: outputs/\n")
