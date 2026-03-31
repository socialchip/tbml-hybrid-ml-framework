# Hybrid Machine Learning Framework for TBML Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Scopus Q1](https://img.shields.io/badge/paper-Scopus%20Q1-green.svg)](#citation)

> **Research Repository** — "A Hybrid Machine Learning Framework for Detecting Trade-Based Money Laundering (TBML) in Cross-Border Finance: Bridging Compliance and Technology"  
> *Target: Expert Systems with Applications / Decision Support Systems (Elsevier, Scopus Q1)*

---

## Overview

This repository contains the **complete Python implementation** of the four-layer Hybrid Machine Learning (HML) framework described in the paper. The framework detects Trade-Based Money Laundering (TBML) in cross-border trade finance data by combining:

- **Layer 1** — Data ingestion, preprocessing & feature engineering pipeline
- **Layer 2** — Unsupervised anomaly screening (Isolation Forest + Autoencoder)
- **Layer 3** — Supervised classification (XGBoost + Random Forest + Stacking Meta-Learner)
- **Layer 4** — Explainable AI (SHAP) + compliance STR narrative generation

### Key Results

| Metric | Value |
|--------|-------|
| AUC-ROC | **0.9742** |
| Precision | **92.3%** |
| Recall | **89.7%** |
| F1-Score | **91.0%** |
| False Positive Rate | **3.1%** |

---

## Repository Structure

```
tbml-hybrid-ml-framework/
├── config/
│   └── config.yaml                  # All hyperparameters & thresholds
├── data/
│   ├── __init__.py
│   └── generate_synthetic_data.py   # Synthetic TBML dataset generator
├── features/
│   ├── __init__.py
│   ├── cpds.py                      # Commodity Price Deviation Scoring
│   ├── jrs.py                       # Jurisdictional Risk Scoring
│   ├── dcs.py                       # Documentary Consistency Scoring
│   ├── bds.py                       # Behavioral Drift Scoring
│   ├── network_features.py          # Counterparty Network Topology
│   ├── temporal_features.py         # Temporal Sequence Anomaly Features
│   └── pipeline.py                  # Master feature engineering pipeline
├── models/
│   ├── __init__.py
│   ├── isolation_forest_model.py    # Isolation Forest anomaly detector
│   ├── autoencoder_model.py         # Autoencoder anomaly detector
│   ├── xgboost_model.py             # XGBoost supervised classifier
│   ├── random_forest_model.py       # Random Forest supervised classifier
│   ├── meta_learner.py              # Stacking meta-learner (Logistic Reg.)
│   └── hybrid_framework.py          # Master HML orchestrator
├── explainability/
│   ├── __init__.py
│   ├── shap_explainer.py            # SHAP TreeExplainer + global importance
│   └── str_narrative.py             # Regulatory STR narrative generator
├── evaluation/
│   ├── __init__.py
│   └── metrics.py                   # All evaluation metrics + benchmarking
├── tests/
│   ├── test_data_generation.py
│   ├── test_features.py
│   └── test_models.py
├── notebooks/
│   └── full_pipeline_walkthrough.py # End-to-end demo script
├── outputs/                         # Auto-generated: reports, plots, models
├── main.py                          # Single entry-point to run full pipeline
├── requirements.txt
├── setup.py
├── .gitignore
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.10 or higher
- pip or conda

### Step 1: Clone the repository
```bash
git clone https://github.com/[your-username]/tbml-hybrid-ml-framework.git
cd tbml-hybrid-ml-framework
```

### Step 2: Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# or
venv\Scripts\activate           # Windows
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

---

## Quick Start

### Run the full pipeline (end-to-end)
```bash
python main.py
```

This will:
1. Generate 250,000 synthetic TBML transactions
2. Run the 6-category feature engineering pipeline
3. Train all models (Isolation Forest, Autoencoder, XGBoost, RF, Meta-Learner)
4. Evaluate on the held-out test set
5. Generate SHAP explanations and STR narratives
6. Save all outputs to `/outputs/`

### Run individual modules

```bash
# Generate data only
python data/generate_synthetic_data.py

# Feature engineering only
python features/pipeline.py

# Train and evaluate models
python models/hybrid_framework.py

# Generate SHAP explanations
python explainability/shap_explainer.py
```

---

## Configuration

All hyperparameters, thresholds, and model settings are centralized in `config/config.yaml`. Key parameters:

```yaml
dataset:
  n_transactions: 250000
  tbml_prevalence: 0.05
  random_seed: 42

models:
  xgboost:
    n_estimators: 1200
    max_depth: 8
    learning_rate: 0.035
    scale_pos_weight: 18.0

  isolation_forest:
    n_estimators: 500
    contamination: 0.05

  classification_threshold: 0.45
  anomaly_gate_threshold: 0.50
```

---

## Modules Documentation

### `data/generate_synthetic_data.py`
Generates 250,000 synthetic cross-border trade transactions with 5 TBML typologies:
- **Over-invoicing** (32%) — price inflated >35% above reference
- **Under-invoicing** (21%) — price deflated >28% below reference
- **Phantom shipment** (18%) — no matching Bill of Lading
- **Multiple invoicing** (16%) — duplicate invoice fingerprints
- **Falsely described goods** (13%) — HS Code / description mismatch

### `features/pipeline.py`
Six-category feature engineering pipeline producing 38 derived features:

| Feature Module | Output Features | FATF Red Flag |
|---|---|---|
| `cpds.py` | Price deviation score, σ-band flag | Over/Under-Invoicing |
| `jrs.py` | Jurisdictional risk composite score | High-risk 3rd countries |
| `dcs.py` | Documentary inconsistency index | Document fraud |
| `bds.py` | Behavioral drift (30/90/365d) | Pattern change |
| `network_features.py` | Betweenness, degree centrality | Shell companies |
| `temporal_features.py` | Settlement z-score, velocity | Timing anomaly |

### `models/hybrid_framework.py`
Orchestrates the full 4-layer pipeline:
1. Anomaly pre-screening (IF + AE → composite score)
2. Supervised classification (XGBoost + RF → stacking)
3. Threshold-optimized binary classification (0.45)

### `explainability/shap_explainer.py`
SHAP TreeExplainer for:
- Global feature importance (beeswarm + bar plots)
- Local per-transaction explanation (waterfall plots)
- Top-5 feature contributions per flagged transaction

### `explainability/str_narrative.py`
Generates regulatory-compliant STR narratives from SHAP output:
- Maps SHAP features to FATF TBML typology language
- Produces structured compliance reports
- Aligned with FATF Trade Finance Guidance (2020)

---

## Regulatory Alignment

| Framework | Coverage |
|-----------|----------|
| FATF Trade Finance Guidance (2006/2008/2020) | ✅ Full typology coverage |
| FATF Recommendations 10, 14, 19, 20 | ✅ CDD, MVTS, EDD, STR |
| EU AMLD5 / AMLD6 | ✅ BO, high-risk countries, predicate offenses |
| EU AI Act — Article 13 (Transparency) | ✅ SHAP audit trail |
| GDPR Article 22 | ✅ Local explainability |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{[AuthorLastName]2026tbml,
  title   = {A Hybrid Machine Learning Framework for Detecting Trade-Based Money 
             Laundering (TBML) in Cross-Border Finance: Bridging Compliance and Technology},
  author  = {[Author Name(s)]},
  journal = {Expert Systems with Applications},
  year    = {2026},
  doi     = {10.XXXX/zenodo.XXXXXXX},
  url     = {https://github.com/[your-username]/tbml-hybrid-ml-framework}
}
```

---

## Reproducibility

All experiments are reproducible with `random_seed: 42` (set in `config/config.yaml`).  
Full results are logged to `outputs/results/` upon each pipeline run.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Contact

For research inquiries, please contact: `[author@university.edu]`  
For code issues, open a GitHub Issue.
