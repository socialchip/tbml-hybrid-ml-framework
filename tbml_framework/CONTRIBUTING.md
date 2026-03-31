# Contributing to TBML Hybrid ML Framework

Thank you for your interest in contributing! This repository supports open peer review and collaborative improvement of the TBML detection research. All contributions — from bug fixes to new typology modules — are welcome.

---

## Ways to Contribute

| Type | Description |
|------|-------------|
| 🐛 **Bug Reports** | Found a defect in the code or data generation logic? Open an Issue. |
| 💡 **Feature Requests** | Suggest new TBML typologies, feature modules, or model variants. |
| 📊 **Dataset Improvements** | Enhance the synthetic data calibration parameters. |
| 🔬 **New Experiments** | Reproduce results, try new hyperparameters, compare new models. |
| 📝 **Documentation** | Improve docstrings, README, or add Jupyter notebook examples. |
| 🔍 **Peer Review Feedback** | Use the issue tracker to submit structured academic feedback. |

---

## Getting Started

### 1. Fork and clone the repository
```bash
git clone https://github.com/[your-username]/tbml-hybrid-ml-framework.git
cd tbml-hybrid-ml-framework
```

### 2. Create a feature branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 3. Install development dependencies
```bash
pip install -r requirements.txt
pip install pytest pytest-cov black isort flake8
```

### 4. Run the existing test suite before making changes
```bash
pytest tests/ -v
```
All tests must pass before submitting a PR.

---

## Code Style

This project follows **PEP 8** with the following conventions:

- **Formatter**: `black` (line length: 88)
- **Import sorter**: `isort`
- **Linter**: `flake8`

Run before committing:
```bash
black .
isort .
flake8 . --max-line-length=100
```

### Docstring Style

All public functions and classes must have NumPy-style docstrings:
```python
def compute_cpds(df: pd.DataFrame, sigma_threshold: float = 2.0) -> pd.DataFrame:
    """
    Commodity Price Deviation Score (CPDS).

    Brief one-line description.

    Longer explanation of the method, its purpose, and any relevant
    research references.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with columns [hs_code, unit_price].
    sigma_threshold : float, optional
        Flag threshold in standard deviations. Default: 2.0.

    Returns
    -------
    pd.DataFrame
        DataFrame with CPDS feature columns appended.

    References
    ----------
    Zdanowicz (2009); FATF TBML Risk Indicators (2020).
    """
```

---

## Adding a New Feature Module

If you want to add a new feature engineering module (e.g., Commodity HS Code NLP module):

1. Create the module in `features/your_module.py`
2. Add it to the master pipeline in `features/pipeline.py` → `build_feature_matrix()`
3. Map the new features to FATF red flags in the module docstring
4. Write unit tests in `tests/test_features.py`
5. Update `config/config.yaml` with any new parameters
6. Update the `README.md` feature table

---

## Adding a New ML Model

To add a new baseline or comparison model:

1. Create the model class in `models/your_model.py` with `fit()`, `predict_proba()`, `predict()`, `save()`, `load()` methods
2. Add the model to the benchmarking loop in `evaluation/metrics.py`
3. Write model unit tests in `tests/test_models.py`
4. Document the model's paper reference in the class docstring

---

## Submitting a Pull Request

1. Ensure all tests pass: `pytest tests/ -v`
2. Ensure code is formatted: `black .`
3. Write a clear PR description:
   - **What** was changed
   - **Why** the change was made
   - **How** to test the change
   - Any **references** (papers, regulatory docs) supporting the change
4. Link to any related Issues

---

## Academic Peer Review

This repository is the companion code for a Scopus Q1 research paper. If you are a peer reviewer or academic collaborator, please:

1. Open a **GitHub Issue** with the label `peer-review`
2. Use the structured feedback template in `/docs/PEER_REVIEW_TEMPLATE.md`
3. Tag issues as `methodology`, `regulatory-accuracy`, `performance`, or `documentation`

All peer review comments will be acknowledged in the paper revision.

---

## Code of Conduct

All contributors are expected to be respectful, constructive, and professional. Academic disagreements should be resolved through evidence and reasoned argument, not personal criticism. Harassment of any kind will not be tolerated.

---

## Citation

If you use or build upon this code in your research, please cite:

```bibtex
@article{[AuthorLastName]2026tbml,
  title   = {A Hybrid Machine Learning Framework for Detecting Trade-Based Money
             Laundering (TBML) in Cross-Border Finance},
  author  = {[Author Name(s)]},
  journal = {Expert Systems with Applications},
  year    = {2026},
  doi     = {10.XXXX/[DOI]}
}
```
