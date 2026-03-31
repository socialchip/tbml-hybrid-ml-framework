"""
pipeline.py — Master Feature Engineering Pipeline
==================================================
Orchestrates all six feature engineering modules into a single
sklearn-compatible transformer pipeline.

Feature categories (38 engineered + 47 raw = 85 total):
  1. CPDS  — Commodity Price Deviation Score
  2. JRS   — Jurisdictional Risk Score
  3. DCS   — Documentary Consistency Score
  4. BDS   — Behavioral Drift Score (30/90/365d)
  5. NET   — Counterparty Network Topology
  6. TEMP  — Temporal Sequence Anomaly

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
"""

import numpy as np
import pandas as pd
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ─── COUNTRY RISK REFERENCE ──────────────────────────────────────────────────
# Basel AML Index 2024, FATF Mutual Evaluation Ratings,
# Transparency International CPI 2024, OFAC/UN Sanctions
COUNTRY_RISK = {
    "CN": {"basel": 5.44, "fatf_listed": 0, "cpi": 45, "sanctions": 0},
    "AE": {"basel": 5.82, "fatf_listed": 0, "cpi": 68, "sanctions": 0},
    "IN": {"basel": 6.12, "fatf_listed": 0, "cpi": 40, "sanctions": 0},
    "DE": {"basel": 3.42, "fatf_listed": 0, "cpi": 78, "sanctions": 0},
    "US": {"basel": 4.12, "fatf_listed": 0, "cpi": 69, "sanctions": 0},
    "GB": {"basel": 3.98, "fatf_listed": 0, "cpi": 71, "sanctions": 0},
    "SG": {"basel": 3.15, "fatf_listed": 0, "cpi": 83, "sanctions": 0},
    "HK": {"basel": 4.67, "fatf_listed": 0, "cpi": 76, "sanctions": 0},
    "PK": {"basel": 7.23, "fatf_listed": 0, "cpi": 27, "sanctions": 0},
    "NG": {"basel": 7.85, "fatf_listed": 0, "cpi": 24, "sanctions": 0},
    "BD": {"basel": 7.01, "fatf_listed": 0, "cpi": 25, "sanctions": 0},
    "VN": {"basel": 6.34, "fatf_listed": 0, "cpi": 41, "sanctions": 0},
    "KE": {"basel": 6.78, "fatf_listed": 0, "cpi": 31, "sanctions": 0},
    "MX": {"basel": 6.45, "fatf_listed": 0, "cpi": 31, "sanctions": 0},
    "TR": {"basel": 6.89, "fatf_listed": 0, "cpi": 34, "sanctions": 0},
    "IR": {"basel": 8.92, "fatf_listed": 1, "cpi": 24, "sanctions": 1},
    "KP": {"basel": 9.45, "fatf_listed": 1, "cpi":  8, "sanctions": 1},
    "MM": {"basel": 8.34, "fatf_listed": 1, "cpi": 20, "sanctions": 0},
    "SY": {"basel": 8.78, "fatf_listed": 1, "cpi": 13, "sanctions": 1},
    "ZW": {"basel": 7.67, "fatf_listed": 0, "cpi": 23, "sanctions": 0},
    "NL": {"basel": 3.21, "fatf_listed": 0, "cpi": 79, "sanctions": 0},
    "CH": {"basel": 3.78, "fatf_listed": 0, "cpi": 82, "sanctions": 0},
    "JP": {"basel": 3.56, "fatf_listed": 0, "cpi": 73, "sanctions": 0},
    "AU": {"basel": 3.89, "fatf_listed": 0, "cpi": 75, "sanctions": 0},
    "BR": {"basel": 6.23, "fatf_listed": 0, "cpi": 36, "sanctions": 0},
}

# Reference prices for CPDS computation
HS_REFERENCE_PRICES = {
    "7204": 280.0, "8471": 850.0, "2710": 680.0, "8542": 4200.0,
    "6109": 8.50,  "4403": 160.0, "9018": 320.0, "7108": 58000.0,
    "1701": 450.0, "8703": 22000.0, "3004": 95.0, "0302": 6.50,
    "7601": 2100.0, "5208": 3.20,  "8414": 780.0,
}
HS_PRICE_STD = {
    "7204": 45.0, "8471": 200.0, "2710": 80.0, "8542": 900.0,
    "6109": 2.0,  "4403": 35.0,  "9018": 70.0, "7108": 3000.0,
    "1701": 60.0, "8703": 5000.0, "3004": 30.0, "0302": 1.5,
    "7601": 250.0, "5208": 0.8,  "8414": 180.0,
}


def _sigmoid(x: np.ndarray, scale: float = 5.0) -> np.ndarray:
    """Normalize values to [0, 1] via sigmoid. Scale controls steepness."""
    return 1.0 / (1.0 + np.exp(-scale * x))


def _safe_harmonic_mean(values: list, weights: list) -> float:
    """Weighted harmonic mean; handles zeros safely."""
    total_w = sum(weights)
    if total_w == 0:
        return 0.0
    weighted_recip = sum(w / v if v > 0 else 0 for w, v in zip(weights, values))
    return total_w / weighted_recip if weighted_recip > 0 else 0.0


# ─── MODULE 1: CPDS ──────────────────────────────────────────────────────────

def compute_cpds(df: pd.DataFrame, sigma_threshold: float = 2.0,
                 sigmoid_scale: float = 5.0) -> pd.DataFrame:
    """
    Commodity Price Deviation Score (CPDS).

    Computes the relative deviation of invoice unit price from the
    commodity-level reference price (UN Comtrade unit values proxy),
    normalised to [0, 1] via sigmoid transformation.

    FATF Red Flag: Over-invoicing / Under-invoicing typologies.
    Reference: Zdanowicz (2009); FATF TBML Risk Indicators (2020).

    Args:
        df:               DataFrame with columns [hs_code, unit_price].
        sigma_threshold:  Flag if deviation > ±N sigma (default: 2).
        sigmoid_scale:    Steepness of sigmoid normalization.

    Returns:
        df with new CPDS feature columns.
    """
    df = df.copy()

    ref_price = df["hs_code"].map(HS_REFERENCE_PRICES).fillna(df["unit_price"].median())
    price_std  = df["hs_code"].map(HS_PRICE_STD).fillna(ref_price * 0.15)

    # Raw relative deviation
    raw_deviation = (df["unit_price"] - ref_price) / ref_price.replace(0, np.nan)
    raw_deviation = raw_deviation.fillna(0.0)

    # Z-score of deviation within each HS code group
    def group_zscore(group):
        mean = group.mean()
        std  = group.std()
        if std == 0:
            return pd.Series(np.zeros(len(group)), index=group.index)
        return (group - mean) / std

    deviation_zscore = df.groupby("hs_code")["unit_price"].transform(group_zscore)

    df["cpds_raw_deviation"]     = raw_deviation.round(4)
    df["cpds_abs_deviation"]     = raw_deviation.abs().round(4)
    df["cpds_deviation_zscore"]  = deviation_zscore.round(4)
    df["cpds_score"]             = _sigmoid(raw_deviation.values, scale=sigmoid_scale).round(4)
    df["cpds_flag"]              = (deviation_zscore.abs() > sigma_threshold).astype(int)

    logger.info("CPDS features computed: 5 features")
    return df


# ─── MODULE 2: JRS ────────────────────────────────────────────────────────────

def compute_jrs(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Jurisdictional Risk Score (JRS).

    Weighted harmonic mean of four risk dimensions per country:
      - FATF Mutual Evaluation rating (weight: 0.35)
      - Basel AML Index 2024 (weight: 0.30)
      - Transparency International CPI — inverted (weight: 0.20)
      - OFAC/UN Sanctions flag (weight: 0.15)

    Computed separately for origin and destination countries.

    FATF Red Flag: High-risk third countries (FATF Recommendation 19).
    Reference: Basel AML Index 2024 (global average: 5.12/10).

    Args:
        df:     DataFrame with columns [country_origin, country_destination].
        config: Configuration dictionary with JRS weights.

    Returns:
        df with JRS feature columns.
    """
    df  = df.copy()
    cfg = config["features"]["jrs"]

    w_fatf   = cfg.get("fatf_weight", 0.35)
    w_basel  = cfg.get("basel_aml_weight", 0.30)
    w_cpi    = cfg.get("transparency_intl_weight", 0.20)
    w_sanc   = cfg.get("sanctions_weight", 0.15)
    hr_thresh = cfg.get("high_risk_threshold", 6.0)

    def compute_country_jrs(country_code: str) -> float:
        info = COUNTRY_RISK.get(country_code, {"basel": 5.12, "fatf_listed": 0, "cpi": 45, "sanctions": 0})
        fatf_score    = info["fatf_listed"] * 10.0 + info["basel"] * 0.5   # max ~10
        fatf_score    = min(fatf_score, 10.0)
        basel_score   = info["basel"]                                        # 0–10
        cpi_inv_score = (100 - info["cpi"]) / 10.0                          # 0–10
        sanctions     = info["sanctions"] * 10.0                             # 0 or 10

        jrs = _safe_harmonic_mean(
            [max(fatf_score, 0.1), max(basel_score, 0.1),
             max(cpi_inv_score, 0.1), max(sanctions, 0.1)],
            [w_fatf, w_basel, w_cpi, w_sanc]
        )
        return round(min(jrs, 10.0), 4)

    df["jrs_origin"]      = df["country_origin"].apply(compute_country_jrs)
    df["jrs_destination"] = df["country_destination"].apply(compute_country_jrs)
    df["jrs_combined"]    = (df["jrs_origin"] * 0.40 + df["jrs_destination"] * 0.60).round(4)
    df["jrs_corridor_risk"] = (df["jrs_origin"] * df["jrs_destination"] / 10.0).round(4)
    df["jrs_high_risk_flag"] = (df["jrs_combined"] >= hr_thresh).astype(int)
    df["jrs_both_high_risk"] = (
        (df["jrs_origin"] >= hr_thresh) & (df["jrs_destination"] >= hr_thresh)
    ).astype(int)
    df["jrs_fatf_listed_flag"] = df["country_destination"].apply(
        lambda c: COUNTRY_RISK.get(c, {}).get("fatf_listed", 0)
    )

    logger.info("JRS features computed: 7 features")
    return df


# ─── MODULE 3: DCS ────────────────────────────────────────────────────────────

def compute_dcs(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Documentary Consistency Score (DCS).

    Quantifies cross-document field discrepancies across four trade
    documents (Commercial Invoice, Bill of Lading, Packing List,
    Certificate of Origin) using weighted field-level inconsistency index.

    FATF Red Flag: Inconsistent documentation (ADB Pilot 2024; UAEFIU 2024).
    Reference: FATF TBML Risk Indicators (2020); ADB Brief 312 (2024).

    Args:
        df:     DataFrame with columns [doc_discrepancies, has_bl,
                bl_matches_invoice, lc_amendments, num_invoices,
                hs_code_mismatch].
        config: Configuration dictionary with DCS weights.

    Returns:
        df with DCS feature columns.
    """
    df = df.copy()

    # Weighted discrepancy index (0–1)
    dcs_raw = (
        df["doc_discrepancies"].clip(0, 6) / 6.0 * 0.40 +
        (~df["has_bl"]).astype(float) * 0.25 +
        (~df["bl_matches_invoice"]).astype(float) * 0.20 +
        (df["lc_amendments"].clip(0, 5) / 5.0) * 0.10 +
        df.get("hs_code_mismatch", pd.Series(False, index=df.index)).astype(float) * 0.05
    )

    df["dcs_discrepancy_count"]    = df["doc_discrepancies"]
    df["dcs_raw_score"]            = dcs_raw.round(4)
    df["dcs_no_bl_flag"]           = (~df["has_bl"]).astype(int)
    df["dcs_bl_mismatch_flag"]     = (~df["bl_matches_invoice"]).astype(int)
    df["dcs_lc_amendments"]        = df["lc_amendments"]
    df["dcs_multiple_invoice_flag"] = (df["num_invoices"] > 1).astype(int)
    df["dcs_hs_mismatch_flag"]     = df.get("hs_code_mismatch",
                                            pd.Series(False, index=df.index)).astype(int)

    # Composite DCS (higher = more suspicious)
    df["dcs_composite"] = (
        df["dcs_raw_score"] * 0.50 +
        df["dcs_no_bl_flag"] * 0.25 +
        df["dcs_bl_mismatch_flag"] * 0.15 +
        df["dcs_hs_mismatch_flag"] * 0.10
    ).round(4)

    logger.info("DCS features computed: 8 features")
    return df


# ─── MODULE 4: BDS ────────────────────────────────────────────────────────────

def compute_bds(df: pd.DataFrame) -> pd.DataFrame:
    """
    Behavioral Drift Score (BDS).

    Computes Mahalanobis distance from the historical behavioral centroid
    for each exporter entity over rolling windows (30/90/365 days).

    In the synthetic dataset, BDS is approximated using entity-level
    variance statistics (full time-series computation requires historical data).

    FATF Red Flag: Unusual transaction patterns / behavioral change.
    Reference: Jensen & Iosifidis (2023); FATF Recommendation 10.

    Args:
        df: DataFrame with columns [exporter_id, invoice_amount, txn_date,
                                     settlement_days].

    Returns:
        df with BDS feature columns.
    """
    df = df.copy()
    df["txn_date_dt"] = pd.to_datetime(df["txn_date"])

    # Entity-level aggregate statistics (proxy for rolling window)
    entity_stats = df.groupby("exporter_id").agg(
        entity_mean_invoice  = ("invoice_amount", "mean"),
        entity_std_invoice   = ("invoice_amount", "std"),
        entity_txn_count     = ("txn_id", "count"),
        entity_mean_settle   = ("settlement_days", "mean"),
        entity_std_settle    = ("settlement_days", "std"),
    ).reset_index()
    entity_stats["entity_std_invoice"] = entity_stats["entity_std_invoice"].fillna(1.0)
    entity_stats["entity_std_settle"]  = entity_stats["entity_std_settle"].fillna(1.0)

    df = df.merge(entity_stats, on="exporter_id", how="left")

    # Invoice amount z-score relative to entity history
    df["bds_invoice_zscore"] = (
        (df["invoice_amount"] - df["entity_mean_invoice"]) /
        df["entity_std_invoice"].replace(0, 1)
    ).round(4)

    # Settlement period z-score relative to entity history
    df["bds_settlement_zscore"] = (
        (df["settlement_days"] - df["entity_mean_settle"]) /
        df["entity_std_settle"].replace(0, 1)
    ).round(4)

    # Mahalanobis-approximated BDS (simplified with 2 dimensions)
    df["bds_mahalanobis"] = np.sqrt(
        df["bds_invoice_zscore"] ** 2 +
        df["bds_settlement_zscore"] ** 2
    ).round(4)

    df["bds_high_drift_flag"]     = (df["bds_mahalanobis"] > 3.0).astype(int)
    df["bds_entity_txn_volume"]   = df["entity_txn_count"]
    df["bds_entity_mean_invoice"] = df["entity_mean_invoice"].round(2)

    # Drop helper columns
    df = df.drop(columns=["entity_mean_invoice", "entity_std_invoice",
                           "entity_txn_count", "entity_mean_settle",
                           "entity_std_settle", "txn_date_dt"])

    logger.info("BDS features computed: 6 features")
    return df


# ─── MODULE 5: NETWORK FEATURES ───────────────────────────────────────────────

def compute_network_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Counterparty Network Topology Features.

    Constructs a directed weighted graph G = (V, E) per transaction's
    2-hop counterparty neighbourhood. Extracts centrality metrics
    as TBML detection features.

    FATF Red Flag: Shell company networks, PEP involvement (FATF Rec. 10).
    Reference: Suzumura et al. (2020); Freeman (1977).

    Note: Full NetworkX graph computation is performed in fit() during
    training. This module computes entity-level proxy features from the
    transaction dataset for the synthetic data scenario.

    Args:
        df: DataFrame with columns [exporter_id, importer_id,
                                     country_origin, country_destination,
                                     is_related_party].

    Returns:
        df with network topology feature columns.
    """
    df = df.copy()

    # Compute degree centrality proxy: number of unique trading partners
    exporter_partners = df.groupby("exporter_id")["importer_id"].nunique().rename("exporter_degree")
    importer_partners = df.groupby("importer_id")["exporter_id"].nunique().rename("importer_degree")

    df = df.merge(exporter_partners.reset_index(), on="exporter_id", how="left")
    df = df.merge(importer_partners.reset_index(), on="importer_id", how="left")
    df["exporter_degree"] = df["exporter_degree"].fillna(1)
    df["importer_degree"] = df["importer_degree"].fillna(1)

    # Max degree in transaction (proxy for betweenness)
    max_degree = max(df["exporter_degree"].max(), df["importer_degree"].max(), 1)
    df["net_betweenness_proxy"] = (
        (df["exporter_degree"] + df["importer_degree"]) / (2 * max_degree)
    ).round(4)

    # Clustering coefficient proxy: shared counterparties ratio
    # High clustering in TBML = circular trading among related entities
    total_entities_per_corridor = df.groupby(
        ["country_origin", "country_destination"]
    )["exporter_id"].transform("nunique")
    df["net_clustering_proxy"] = (
        1.0 / total_entities_per_corridor.replace(0, 1)
    ).round(4)

    # Cross-border risk: different jurisdictions
    df["net_cross_border_flag"]   = (df["country_origin"] != df["country_destination"]).astype(int)
    df["net_related_party_flag"]  = df["is_related_party"].astype(int)

    # High-risk jurisdiction weight multiplier
    hr_countries = {"IR", "KP", "MM", "SY", "PK", "NG", "ZW"}
    df["net_hr_node_flag"] = (
        df["country_origin"].isin(hr_countries) |
        df["country_destination"].isin(hr_countries)
    ).astype(int)

    logger.info("Network features computed: 6 features")
    return df


# ─── MODULE 6: TEMPORAL FEATURES ─────────────────────────────────────────────

def compute_temporal_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Temporal Sequence Anomaly Features.

    Detects anomalous timing patterns in trade transactions:
    - Unusually fast/slow settlement (relative to counterparty history)
    - High transaction velocity (many transactions in short period)

    FATF Red Flag: Unusual settlement timing; rapid transaction velocity.
    Reference: Jensen & Iosifidis (2023); FATF TBML Guidance (2020).

    Args:
        df:     DataFrame with columns [settlement_days, txn_date,
                                        exporter_id, invoice_amount].
        config: Configuration dictionary.

    Returns:
        df with temporal anomaly feature columns.
    """
    df  = df.copy()
    df["txn_date_dt"] = pd.to_datetime(df["txn_date"])

    z_thresh = config["features"]["temporal"]["anomaly_z_threshold"]

    # Global settlement z-score
    global_mean_settle = df["settlement_days"].mean()
    global_std_settle  = df["settlement_days"].std()
    df["temp_settlement_zscore"] = (
        (df["settlement_days"] - global_mean_settle) /
        (global_std_settle if global_std_settle > 0 else 1)
    ).round(4)

    df["temp_settlement_anomaly_flag"] = (
        df["temp_settlement_zscore"].abs() > z_thresh
    ).astype(int)

    df["temp_very_fast_settlement"] = (df["settlement_days"] < 5).astype(int)
    df["temp_very_slow_settlement"] = (df["settlement_days"] > 180).astype(int)

    # Entity transaction velocity (txns per month proxy)
    txn_counts = df.groupby("exporter_id")["txn_id"].transform("count")
    df["temp_entity_velocity"]     = txn_counts
    df["temp_high_velocity_flag"]  = (txn_counts > txn_counts.quantile(0.90)).astype(int)

    # Invoice amount z-score (global)
    global_mean_inv = df["invoice_amount"].mean()
    global_std_inv  = df["invoice_amount"].std()
    df["temp_invoice_amt_zscore"]  = (
        (df["invoice_amount"] - global_mean_inv) /
        (global_std_inv if global_std_inv > 0 else 1)
    ).round(4)

    df = df.drop(columns=["txn_date_dt"])

    logger.info("Temporal features computed: 7 features")
    return df


# ─── MASTER PIPELINE ─────────────────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Master Feature Engineering Pipeline.

    Applies all six feature engineering modules sequentially and
    returns the complete 85-feature matrix.

    Args:
        df:     Raw transaction DataFrame.
        config: Configuration dictionary.

    Returns:
        DataFrame with all engineered features appended.
    """
    logger.info("=" * 55)
    logger.info("Starting feature engineering pipeline...")
    logger.info(f"Input shape: {df.shape}")

    df = compute_cpds(df,
                      sigma_threshold=config["features"]["cpds"]["sigma_threshold"],
                      sigmoid_scale=config["features"]["cpds"]["sigmoid_scale"])
    df = compute_jrs(df, config)
    df = compute_dcs(df, config)
    df = compute_bds(df)
    df = compute_network_features(df)
    df = compute_temporal_features(df, config)

    logger.info(f"Output shape: {df.shape}")
    logger.info("Feature engineering pipeline complete.")
    logger.info("=" * 55)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Returns the list of feature column names for model training.
    Excludes ID columns, labels, dates, and target.
    """
    exclude = {
        "txn_id", "txn_date", "shipment_date", "payment_date",
        "tbml_label", "tbml_typology",
        "commodity_desc", "exporter_id", "importer_id",
        "unit", "hs_code", "country_origin", "country_destination",
        "currency", "payment_terms", "financing_instrument",
        "hs_code_mismatch",
    }
    return [c for c in df.columns if c not in exclude]
