"""
test_data_generation.py
=======================
Unit and integration tests for the synthetic TBML dataset generator.

Run with:
    pytest tests/test_data_generation.py -v
    pytest tests/test_data_generation.py -v --cov=data
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate_synthetic_data import (
    SyntheticTBMLGenerator,
    split_dataset,
    HS_CODE_REFERENCE,
    COUNTRIES,
)


# ─── FIXTURES ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def minimal_config():
    """Minimal config for fast unit tests (1,000 transactions)."""
    return {
        "dataset": {
            "n_transactions":    1000,
            "tbml_prevalence":   0.05,
            "random_seed":       42,
            "train_ratio":       0.70,
            "val_ratio":         0.15,
            "test_ratio":        0.15,
            "output_path":       "outputs/test_data/",
            "n_entities":        200,
            "legal_entity_tbml_rate": 0.94,
            "typology_weights": {
                "over_invoicing":    0.32,
                "under_invoicing":   0.21,
                "phantom_shipment":  0.18,
                "multiple_invoicing":0.16,
                "false_description": 0.13,
            },
            "over_invoicing_price_deviation_min":   0.35,
            "over_invoicing_price_deviation_max":   1.20,
            "under_invoicing_price_deviation_min": -0.55,
            "under_invoicing_price_deviation_max": -0.28,
        },
        "outputs": {"base_path": "outputs/"}
    }


@pytest.fixture(scope="module")
def generated_dataset(minimal_config):
    """Generate a small dataset once for the full test module."""
    gen = SyntheticTBMLGenerator(minimal_config)
    return gen.generate()


# ─── REFERENCE DATA TESTS ─────────────────────────────────────────────────────

class TestReferenceData:
    def test_hs_codes_not_empty(self):
        assert len(HS_CODE_REFERENCE) > 0

    def test_hs_code_fields_complete(self):
        for code, info in HS_CODE_REFERENCE.items():
            assert "ref_price"  in info, f"Missing ref_price for {code}"
            assert "price_std"  in info, f"Missing price_std for {code}"
            assert "desc"       in info, f"Missing desc for {code}"
            assert info["ref_price"] > 0, f"Non-positive ref_price for {code}"
            assert info["price_std"] > 0, f"Non-positive price_std for {code}"

    def test_countries_not_empty(self):
        assert len(COUNTRIES) > 0

    def test_country_fields_complete(self):
        required = {"name", "basel_aml", "fatf_listed", "cpi"}
        for code, info in COUNTRIES.items():
            assert required.issubset(info.keys()), \
                f"Missing fields in country {code}: {required - set(info.keys())}"

    def test_country_risk_scores_valid_range(self):
        for code, info in COUNTRIES.items():
            assert 0 <= info["basel_aml"] <= 10, \
                f"Basel AML score out of range [0,10] for {code}"
            assert 0 <= info["cpi"] <= 100, \
                f"CPI out of range [0,100] for {code}"
            assert info["fatf_listed"] in (True, False, 0, 1)


# ─── GENERATOR INITIALISATION ─────────────────────────────────────────────────

class TestGeneratorInit:
    def test_generator_creates_entity_pool(self, minimal_config):
        gen = SyntheticTBMLGenerator(minimal_config)
        assert gen.entities is not None
        assert len(gen.entities) == minimal_config["dataset"]["n_entities"]

    def test_entity_pool_columns(self, minimal_config):
        gen = SyntheticTBMLGenerator(minimal_config)
        required_cols = {"entity_id", "entity_type", "country",
                         "is_pep", "is_sanctioned", "years_active",
                         "beneficial_ownership_layers", "is_shell_proxy"}
        assert required_cols.issubset(gen.entities.columns)

    def test_entity_ids_unique(self, minimal_config):
        gen = SyntheticTBMLGenerator(minimal_config)
        assert gen.entities["entity_id"].nunique() == len(gen.entities)


# ─── DATASET SHAPE & SCHEMA ───────────────────────────────────────────────────

class TestDatasetSchema:
    def test_dataset_row_count(self, generated_dataset, minimal_config):
        n = minimal_config["dataset"]["n_transactions"]
        assert len(generated_dataset) == n, \
            f"Expected {n} rows, got {len(generated_dataset)}"

    def test_required_columns_present(self, generated_dataset):
        required_cols = [
            "txn_id", "txn_date", "hs_code", "unit_price", "reference_price",
            "quantity", "invoice_amount", "currency", "country_origin",
            "country_destination", "exporter_id", "importer_id",
            "doc_discrepancies", "lc_amendments", "num_invoices",
            "has_bl", "bl_matches_invoice", "settlement_days",
            "tbml_label", "tbml_typology",
        ]
        for col in required_cols:
            assert col in generated_dataset.columns, f"Missing column: {col}"

    def test_no_null_labels(self, generated_dataset):
        assert generated_dataset["tbml_label"].isnull().sum() == 0

    def test_no_null_txn_ids(self, generated_dataset):
        assert generated_dataset["txn_id"].isnull().sum() == 0

    def test_txn_ids_unique(self, generated_dataset):
        assert generated_dataset["txn_id"].nunique() == len(generated_dataset)

    def test_binary_labels(self, generated_dataset):
        unique_labels = set(generated_dataset["tbml_label"].unique())
        assert unique_labels.issubset({0, 1}), \
            f"Non-binary labels found: {unique_labels}"


# ─── TBML PREVALENCE & TYPOLOGY ───────────────────────────────────────────────

class TestTBMLDistribution:
    def test_tbml_prevalence_approximate(self, generated_dataset, minimal_config):
        target = minimal_config["dataset"]["tbml_prevalence"]
        actual = generated_dataset["tbml_label"].mean()
        assert abs(actual - target) < 0.02, \
            f"TBML prevalence {actual:.3f} deviates >2pp from target {target}"

    def test_all_five_typologies_present(self, generated_dataset):
        expected = {
            "over_invoicing", "under_invoicing", "phantom_shipment",
            "multiple_invoicing", "false_description"
        }
        tbml_df   = generated_dataset[generated_dataset["tbml_label"] == 1]
        actual    = set(tbml_df["tbml_typology"].unique())
        missing   = expected - actual
        assert not missing, f"Missing typologies: {missing}"

    def test_normal_transactions_labelled_none(self, generated_dataset):
        normal = generated_dataset[generated_dataset["tbml_label"] == 0]
        assert (normal["tbml_typology"] == "none").all(), \
            "Normal transactions should have typology='none'"

    def test_typology_weights_approximate(self, generated_dataset, minimal_config):
        weights  = minimal_config["dataset"]["typology_weights"]
        tbml_df  = generated_dataset[generated_dataset["tbml_label"] == 1]
        n_tbml   = len(tbml_df)
        for typ, expected_w in weights.items():
            actual_w = (tbml_df["tbml_typology"] == typ).sum() / n_tbml
            assert abs(actual_w - expected_w) < 0.06, \
                f"{typ}: expected ~{expected_w:.2f}, got {actual_w:.2f}"


# ─── TBML INJECTION LOGIC ─────────────────────────────────────────────────────

class TestTBMLInjectionLogic:
    def test_over_invoicing_price_above_reference(self, generated_dataset):
        oi = generated_dataset[generated_dataset["tbml_typology"] == "over_invoicing"]
        if len(oi) == 0:
            pytest.skip("No over-invoicing samples in small dataset")
        deviation = (oi["unit_price"] - oi["reference_price"]) / oi["reference_price"]
        assert (deviation > 0.30).mean() > 0.85, \
            "Most over-invoicing transactions should have >30% positive price deviation"

    def test_under_invoicing_price_below_reference(self, generated_dataset):
        ui = generated_dataset[generated_dataset["tbml_typology"] == "under_invoicing"]
        if len(ui) == 0:
            pytest.skip("No under-invoicing samples in small dataset")
        deviation = (ui["unit_price"] - ui["reference_price"]) / ui["reference_price"]
        assert (deviation < -0.20).mean() > 0.85, \
            "Most under-invoicing transactions should have >20% negative price deviation"

    def test_phantom_shipments_lack_bl(self, generated_dataset):
        ps = generated_dataset[generated_dataset["tbml_typology"] == "phantom_shipment"]
        if len(ps) == 0:
            pytest.skip("No phantom shipment samples in small dataset")
        no_bl_rate = (~ps["has_bl"]).mean()
        assert no_bl_rate > 0.90, \
            f"Phantom shipments should mostly lack B/L; got {no_bl_rate:.2f}"

    def test_multiple_invoicing_has_multiple_invoices(self, generated_dataset):
        mi = generated_dataset[generated_dataset["tbml_typology"] == "multiple_invoicing"]
        if len(mi) == 0:
            pytest.skip("No multiple invoicing samples in small dataset")
        multi_rate = (mi["num_invoices"] > 1).mean()
        assert multi_rate > 0.90, \
            f"Multiple invoicing should mostly have >1 invoice; got {multi_rate:.2f}"

    def test_invoice_amounts_positive(self, generated_dataset):
        assert (generated_dataset["invoice_amount"] > 0).all(), \
            "All invoice amounts must be positive"

    def test_quantities_positive(self, generated_dataset):
        assert (generated_dataset["quantity"] > 0).all(), \
            "All quantities must be positive"

    def test_settlement_days_reasonable(self, generated_dataset):
        # Phantom shipments can have very short settlement
        non_phantom = generated_dataset[
            generated_dataset["tbml_typology"] != "phantom_shipment"
        ]
        assert (non_phantom["settlement_days"] > 0).all()


# ─── TRAIN / VAL / TEST SPLIT ─────────────────────────────────────────────────

class TestDataSplitting:
    def test_split_sizes_sum_to_total(self, generated_dataset, minimal_config):
        train_df, val_df, test_df = split_dataset(generated_dataset, minimal_config)
        total = len(train_df) + len(val_df) + len(test_df)
        assert total == len(generated_dataset), \
            f"Split sizes {total} != total {len(generated_dataset)}"

    def test_split_no_overlap(self, generated_dataset, minimal_config):
        train_df, val_df, test_df = split_dataset(generated_dataset, minimal_config)
        train_ids = set(train_df["txn_id"])
        val_ids   = set(val_df["txn_id"])
        test_ids  = set(test_df["txn_id"])
        assert not (train_ids & val_ids), "Train/Val overlap detected"
        assert not (train_ids & test_ids), "Train/Test overlap detected"
        assert not (val_ids & test_ids), "Val/Test overlap detected"

    def test_stratified_split_preserves_prevalence(self, generated_dataset, minimal_config):
        target = minimal_config["dataset"]["tbml_prevalence"]
        train_df, val_df, test_df = split_dataset(generated_dataset, minimal_config)
        for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
            actual = df["tbml_label"].mean()
            assert abs(actual - target) < 0.03, \
                f"{name} set TBML prevalence {actual:.3f} deviates >3pp from {target}"

    def test_train_ratio_approximate(self, generated_dataset, minimal_config):
        train_df, val_df, test_df = split_dataset(generated_dataset, minimal_config)
        actual_ratio = len(train_df) / len(generated_dataset)
        target_ratio = minimal_config["dataset"]["train_ratio"]
        assert abs(actual_ratio - target_ratio) < 0.05, \
            f"Train ratio {actual_ratio:.2f} deviates from {target_ratio}"

    def test_reproducibility_with_same_seed(self, generated_dataset, minimal_config):
        train1, _, _ = split_dataset(generated_dataset, minimal_config)
        train2, _, _ = split_dataset(generated_dataset, minimal_config)
        assert list(train1["txn_id"]) == list(train2["txn_id"]), \
            "Split should be reproducible with the same random seed"
