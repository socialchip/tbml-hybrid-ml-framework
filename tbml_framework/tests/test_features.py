"""
test_features.py
================
Unit tests for all six feature engineering modules.

Run with:
    pytest tests/test_features.py -v
    pytest tests/test_features.py -v --cov=features
"""

import pytest
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.pipeline import (
    compute_cpds,
    compute_jrs,
    compute_dcs,
    compute_bds,
    compute_network_features,
    compute_temporal_features,
    build_feature_matrix,
    get_feature_columns,
)


# ─── FIXTURES ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sample_config():
    return {
        "features": {
            "cpds": {"sigma_threshold": 2.0, "sigmoid_scale": 5.0},
            "jrs": {
                "fatf_weight": 0.35, "basel_aml_weight": 0.30,
                "transparency_intl_weight": 0.20, "sanctions_weight": 0.15,
                "high_risk_threshold": 6.0,
            },
            "dcs": {
                "fields_checked": ["entity_name"],
                "discrepancy_weights": {"entity_name": 1.0},
                "high_risk_dcs_percentile": 10,
            },
            "bds":     {"window_days": [30, 90, 365]},
            "network": {"hop_radius": 2, "high_risk_weight_multiplier": 3.0},
            "temporal": {
                "settlement_lookback_months": 12,
                "anomaly_z_threshold": 2.5,
            },
            "total_raw_features": 47,
            "total_engineered_features": 38,
            "total_features": 85,
        }
    }


@pytest.fixture(scope="module")
def sample_df():
    """Minimal DataFrame covering all feature modules."""
    np.random.seed(42)
    n = 200
    hs_codes  = ["7204", "8471", "2710", "6109", "1701"]
    countries = ["CN", "AE", "DE", "US", "PK", "IR", "NG", "GB"]
    entity_ids = [f"ENT{i:04d}" for i in range(50)]

    return pd.DataFrame({
        "txn_id":             [f"TXN{i:06d}" for i in range(n)],
        "txn_date":           pd.date_range("2021-01-01", periods=n, freq="2D").strftime("%Y-%m-%d"),
        "hs_code":            np.random.choice(hs_codes, n),
        "unit_price":         np.random.lognormal(5.5, 0.5, n),
        "reference_price":    np.random.lognormal(5.5, 0.3, n),
        "quantity":           np.random.lognormal(4.0, 1.0, n),
        "invoice_amount":     np.random.lognormal(9.0, 1.5, n),
        "country_origin":     np.random.choice(countries, n),
        "country_destination":np.random.choice(countries, n),
        "exporter_id":        np.random.choice(entity_ids, n),
        "importer_id":        np.random.choice(entity_ids, n),
        "doc_discrepancies":  np.random.randint(0, 6, n),
        "has_bl":             np.random.choice([True, False], n, p=[0.85, 0.15]),
        "bl_matches_invoice": np.random.choice([True, False], n, p=[0.90, 0.10]),
        "lc_amendments":      np.random.randint(0, 4, n),
        "num_invoices":       np.random.choice([1, 1, 1, 2, 3], n),
        "hs_code_mismatch":   np.random.choice([True, False], n, p=[0.10, 0.90]),
        "settlement_days":    np.random.randint(10, 120, n),
        "is_related_party":   np.random.choice([True, False], n, p=[0.10, 0.90]),
        "tbml_label":         np.random.choice([0, 1], n, p=[0.95, 0.05]),
        "tbml_typology":      np.random.choice(
            ["none", "over_invoicing", "phantom_shipment"], n,
            p=[0.95, 0.03, 0.02]
        ),
    })


# ─── CPDS TESTS ───────────────────────────────────────────────────────────────

class TestCPDS:
    def test_cpds_columns_created(self, sample_df):
        result = compute_cpds(sample_df)
        expected_cols = [
            "cpds_raw_deviation", "cpds_abs_deviation",
            "cpds_deviation_zscore", "cpds_score", "cpds_flag"
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing CPDS column: {col}"

    def test_cpds_score_bounded(self, sample_df):
        result = compute_cpds(sample_df)
        assert result["cpds_score"].between(0, 1).all(), \
            "CPDS score must be in [0, 1]"

    def test_cpds_flag_binary(self, sample_df):
        result = compute_cpds(sample_df)
        assert result["cpds_flag"].isin([0, 1]).all(), \
            "CPDS flag must be binary (0 or 1)"

    def test_cpds_abs_deviation_nonnegative(self, sample_df):
        result = compute_cpds(sample_df)
        assert (result["cpds_abs_deviation"] >= 0).all(), \
            "Absolute deviation must be non-negative"

    def test_cpds_no_nulls(self, sample_df):
        result = compute_cpds(sample_df)
        cpds_cols = [c for c in result.columns if c.startswith("cpds_")]
        for col in cpds_cols:
            assert result[col].isnull().sum() == 0, f"Nulls in {col}"

    def test_cpds_over_invoicing_detection(self):
        """Extreme over-invoicing should produce high CPDS score."""
        df = pd.DataFrame({
            "hs_code":      ["7204"],
            "unit_price":   [700.0],   # 2.5x reference price of 280
            "reference_price": [280.0],
        })
        result = compute_cpds(df)
        assert result["cpds_score"].iloc[0] > 0.9, \
            "Extreme over-invoicing should yield CPDS score > 0.9"

    def test_cpds_under_invoicing_detection(self):
        """Extreme under-invoicing should produce low CPDS score (<0.1)."""
        df = pd.DataFrame({
            "hs_code":      ["7204"],
            "unit_price":   [50.0],   # ~18% of reference price
            "reference_price": [280.0],
        })
        result = compute_cpds(df)
        assert result["cpds_score"].iloc[0] < 0.1, \
            "Extreme under-invoicing should yield CPDS score < 0.1"

    def test_cpds_fair_price_near_neutral(self):
        """Fair market price should produce CPDS score near 0.5."""
        df = pd.DataFrame({
            "hs_code":      ["7204"],
            "unit_price":   [280.0],  # Exactly at reference
            "reference_price": [280.0],
        })
        result = compute_cpds(df)
        assert 0.40 < result["cpds_score"].iloc[0] < 0.60, \
            "Fair price should yield CPDS score near 0.5"


# ─── JRS TESTS ────────────────────────────────────────────────────────────────

class TestJRS:
    def test_jrs_columns_created(self, sample_df, sample_config):
        result = compute_jrs(sample_df, sample_config)
        expected_cols = [
            "jrs_origin", "jrs_destination", "jrs_combined",
            "jrs_corridor_risk", "jrs_high_risk_flag",
            "jrs_both_high_risk", "jrs_fatf_listed_flag"
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing JRS column: {col}"

    def test_jrs_scores_in_valid_range(self, sample_df, sample_config):
        result = compute_jrs(sample_df, sample_config)
        for col in ["jrs_origin", "jrs_destination", "jrs_combined"]:
            assert result[col].between(0, 10).all(), \
                f"{col} out of [0, 10] range"

    def test_jrs_flags_binary(self, sample_df, sample_config):
        result = compute_jrs(sample_df, sample_config)
        for col in ["jrs_high_risk_flag", "jrs_both_high_risk", "jrs_fatf_listed_flag"]:
            assert result[col].isin([0, 1]).all(), f"{col} must be binary"

    def test_jrs_fatf_listed_country_high_risk(self, sample_config):
        """Iran (IR) is FATF-listed — should have jrs_fatf_listed_flag=1."""
        df = pd.DataFrame({
            "country_origin":      ["DE"],
            "country_destination": ["IR"],
        })
        result = compute_jrs(df, sample_config)
        assert result["jrs_fatf_listed_flag"].iloc[0] == 1, \
            "FATF-listed country destination should set fatf_listed_flag=1"

    def test_jrs_low_risk_country_scores_lower(self, sample_config):
        """Germany (low-risk) should have lower JRS than Pakistan (high-risk)."""
        df = pd.DataFrame({
            "country_origin":      ["DE", "PK"],
            "country_destination": ["DE", "NG"],
        })
        result = compute_jrs(df, sample_config)
        assert result["jrs_combined"].iloc[0] < result["jrs_combined"].iloc[1], \
            "DE corridor should be lower risk than PK/NG corridor"


# ─── DCS TESTS ────────────────────────────────────────────────────────────────

class TestDCS:
    def test_dcs_columns_created(self, sample_df, sample_config):
        result = compute_dcs(sample_df, sample_config)
        expected_cols = [
            "dcs_discrepancy_count", "dcs_raw_score", "dcs_no_bl_flag",
            "dcs_bl_mismatch_flag", "dcs_lc_amendments",
            "dcs_multiple_invoice_flag", "dcs_hs_mismatch_flag", "dcs_composite"
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing DCS column: {col}"

    def test_dcs_composite_bounded(self, sample_df, sample_config):
        result = compute_dcs(sample_df, sample_config)
        assert result["dcs_composite"].between(0, 1).all(), \
            "DCS composite must be in [0, 1]"

    def test_dcs_no_bl_flag_correct(self, sample_df, sample_config):
        result = compute_dcs(sample_df, sample_config)
        no_bl_mask = ~sample_df["has_bl"]
        assert (result.loc[no_bl_mask, "dcs_no_bl_flag"] == 1).all(), \
            "Transactions without B/L should have dcs_no_bl_flag=1"

    def test_dcs_phantom_shipment_has_high_score(self, sample_config):
        """Phantom shipment characteristics should yield high DCS score."""
        df = pd.DataFrame({
            "doc_discrepancies":   [5],
            "has_bl":              [False],
            "bl_matches_invoice":  [False],
            "lc_amendments":       [3],
            "num_invoices":        [2],
            "hs_code_mismatch":    [True],
        })
        result = compute_dcs(df, sample_config)
        assert result["dcs_composite"].iloc[0] > 0.7, \
            "Phantom shipment characteristics should yield DCS > 0.7"

    def test_dcs_clean_transaction_has_low_score(self, sample_config):
        """Clean transaction should yield low DCS score."""
        df = pd.DataFrame({
            "doc_discrepancies":   [0],
            "has_bl":              [True],
            "bl_matches_invoice":  [True],
            "lc_amendments":       [0],
            "num_invoices":        [1],
            "hs_code_mismatch":    [False],
        })
        result = compute_dcs(df, sample_config)
        assert result["dcs_composite"].iloc[0] < 0.15, \
            "Clean transaction should yield DCS < 0.15"


# ─── BDS TESTS ────────────────────────────────────────────────────────────────

class TestBDS:
    def test_bds_columns_created(self, sample_df):
        result = compute_bds(sample_df)
        expected_cols = [
            "bds_invoice_zscore", "bds_settlement_zscore",
            "bds_mahalanobis", "bds_high_drift_flag",
            "bds_entity_txn_volume", "bds_entity_mean_invoice"
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing BDS column: {col}"

    def test_bds_mahalanobis_nonnegative(self, sample_df):
        result = compute_bds(sample_df)
        assert (result["bds_mahalanobis"] >= 0).all(), \
            "Mahalanobis distance must be non-negative"

    def test_bds_high_drift_flag_binary(self, sample_df):
        result = compute_bds(sample_df)
        assert result["bds_high_drift_flag"].isin([0, 1]).all(), \
            "BDS drift flag must be binary"

    def test_bds_entity_volume_positive(self, sample_df):
        result = compute_bds(sample_df)
        assert (result["bds_entity_txn_volume"] >= 1).all(), \
            "Entity transaction volume must be >= 1"

    def test_bds_no_nulls(self, sample_df):
        result = compute_bds(sample_df)
        bds_cols = [c for c in result.columns if c.startswith("bds_")]
        for col in bds_cols:
            assert result[col].isnull().sum() == 0, f"Nulls in {col}"


# ─── NETWORK FEATURE TESTS ────────────────────────────────────────────────────

class TestNetworkFeatures:
    def test_network_columns_created(self, sample_df):
        result = compute_network_features(sample_df)
        expected_cols = [
            "exporter_degree", "importer_degree",
            "net_betweenness_proxy", "net_clustering_proxy",
            "net_cross_border_flag", "net_related_party_flag", "net_hr_node_flag"
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing network column: {col}"

    def test_degree_features_positive(self, sample_df):
        result = compute_network_features(sample_df)
        assert (result["exporter_degree"] >= 1).all()
        assert (result["importer_degree"] >= 1).all()

    def test_betweenness_bounded(self, sample_df):
        result = compute_network_features(sample_df)
        assert result["net_betweenness_proxy"].between(0, 1).all(), \
            "Betweenness proxy must be in [0, 1]"

    def test_cross_border_flag_correct(self, sample_df):
        result = compute_network_features(sample_df)
        expected = (sample_df["country_origin"] != sample_df["country_destination"]).astype(int)
        pd.testing.assert_series_equal(
            result["net_cross_border_flag"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False
        )

    def test_related_party_flag_correct(self, sample_df):
        result = compute_network_features(sample_df)
        assert (result["net_related_party_flag"] == sample_df["is_related_party"].astype(int)).all()


# ─── TEMPORAL FEATURE TESTS ───────────────────────────────────────────────────

class TestTemporalFeatures:
    def test_temporal_columns_created(self, sample_df, sample_config):
        result = compute_temporal_features(sample_df, sample_config)
        expected_cols = [
            "temp_settlement_zscore", "temp_settlement_anomaly_flag",
            "temp_very_fast_settlement", "temp_very_slow_settlement",
            "temp_entity_velocity", "temp_high_velocity_flag",
            "temp_invoice_amt_zscore"
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing temporal column: {col}"

    def test_anomaly_flags_binary(self, sample_df, sample_config):
        result = compute_temporal_features(sample_df, sample_config)
        for col in ["temp_settlement_anomaly_flag", "temp_very_fast_settlement",
                    "temp_very_slow_settlement", "temp_high_velocity_flag"]:
            assert result[col].isin([0, 1]).all(), f"{col} must be binary"

    def test_very_fast_settlement_correct(self, sample_df, sample_config):
        result = compute_temporal_features(sample_df, sample_config)
        expected = (sample_df["settlement_days"] < 5).astype(int)
        assert (result["temp_very_fast_settlement"] == expected.values).all()

    def test_entity_velocity_positive(self, sample_df, sample_config):
        result = compute_temporal_features(sample_df, sample_config)
        assert (result["temp_entity_velocity"] >= 1).all()


# ─── MASTER PIPELINE TESTS ────────────────────────────────────────────────────

class TestMasterPipeline:
    def test_pipeline_adds_features(self, sample_df, sample_config):
        n_cols_before = len(sample_df.columns)
        result = build_feature_matrix(sample_df, sample_config)
        n_cols_after = len(result.columns)
        assert n_cols_after > n_cols_before, \
            "Pipeline should add engineered feature columns"

    def test_pipeline_no_row_loss(self, sample_df, sample_config):
        result = build_feature_matrix(sample_df, sample_config)
        assert len(result) == len(sample_df), \
            "Pipeline must not drop any rows"

    def test_get_feature_columns_excludes_ids(self, sample_df, sample_config):
        result = build_feature_matrix(sample_df, sample_config)
        feature_cols = get_feature_columns(result)
        excluded = {"txn_id", "tbml_label", "tbml_typology",
                    "txn_date", "shipment_date", "payment_date"}
        for col in excluded:
            assert col not in feature_cols, \
                f"ID/label column '{col}' should not be in feature list"

    def test_feature_columns_all_numeric(self, sample_df, sample_config):
        result = build_feature_matrix(sample_df, sample_config)
        feature_cols = get_feature_columns(result)
        non_numeric = [
            c for c in feature_cols
            if not pd.api.types.is_numeric_dtype(result[c])
        ]
        assert not non_numeric, \
            f"Non-numeric feature columns found: {non_numeric}"

    def test_pipeline_no_infinite_values(self, sample_df, sample_config):
        result = build_feature_matrix(sample_df, sample_config)
        feature_cols = get_feature_columns(result)
        for col in feature_cols:
            has_inf = np.isinf(result[col].values).any()
            assert not has_inf, f"Infinite values in feature column: {col}"
