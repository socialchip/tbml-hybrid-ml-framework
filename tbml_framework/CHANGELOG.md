# Changelog

All notable changes to the TBML Hybrid ML Framework are documented here.
Format: [Semantic Versioning](https://semver.org/)

---

## [1.0.0] — 2026-03-31 — Initial Public Release

### Added
- **Four-layer HML architecture**: Isolation Forest + Autoencoder (unsupervised) → XGBoost + Random Forest + Stacking Meta-Learner (supervised) → SHAP XAI → STR Narrative
- **Synthetic dataset generator** (`data/generate_synthetic_data.py`): 250,000 transactions, 5 TBML typologies, calibrated against UAEFIU (2024) and ADB Pilot (2024)
- **Six-category feature engineering pipeline** (`features/pipeline.py`): CPDS, JRS, DCS, BDS, Network Topology, Temporal Anomaly
- **Isolation Forest detector** (`models/isolation_forest_model.py`): 500 trees, contamination=0.05
- **Autoencoder anomaly detector** (`models/autoencoder_model.py`): 85→64→32→16→32→64→85 symmetric architecture, TF fallback to sklearn PCA
- **XGBoost TBML classifier** (`models/supervised_models.py`): Bayesian HPO (Optuna), SMOTE-ENN resampling, scale_pos_weight=18.0
- **Random Forest TBML classifier** (`models/supervised_models.py`): balanced_subsample class weighting
- **Stacking meta-learner** (`models/meta_learner.py`): Logistic Regression on 5-fold OOF predictions, threshold=0.45
- **SHAP TreeExplainer** (`explainability/shap_explainer.py`): Global beeswarm/bar plots + local waterfall plots + feature group importance
- **STR Narrative Generator** (`explainability/str_narrative.py`): FATF TBML typology language mapping, JSON + text report formats
- **Comprehensive evaluation module** (`evaluation/metrics.py`): AUC-ROC, Precision, Recall, F1, FPR, bootstrap CIs, typology-level breakdown, ablation support, ROC/PR curve plots
- **Full test suite** (`tests/`): 60+ unit and integration tests across data, features, and models
- **End-to-end demo** (`notebooks/full_pipeline_walkthrough.py`)
- **Regulatory alignment**: FATF TBML Guidance (2006/2008/2020), FATF Recs. 10/14/19/20, AMLD5/AMLD6, EU AI Act Art. 13
- MIT License
- Full documentation (README, CONTRIBUTING, CHANGELOG)

### Performance (250K dataset)
| Metric | Value |
|--------|-------|
| AUC-ROC | 0.9742 |
| Precision | 92.3% |
| Recall | 89.7% |
| F1-Score | 91.0% |
| FPR | 3.1% |

---

## [Unreleased] — Planned for v1.1.0

### Planned
- [ ] Real-time Kafka/Flink streaming integration
- [ ] LLM-based HS code semantic consistency checker (fine-tuned BERT)
- [ ] Federated learning architecture for multi-jurisdictional deployment
- [ ] Confidence interval tables in evaluation output
- [ ] Jupyter notebook version of the demo walkthrough
- [ ] Docker container for reproducible deployment
- [ ] GitHub Actions CI/CD pipeline
- [ ] Pre-trained model weights on full 250K dataset (via GitHub Releases)
