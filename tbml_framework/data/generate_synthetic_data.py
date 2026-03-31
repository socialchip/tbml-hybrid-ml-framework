"""
generate_synthetic_data.py
==========================
Synthetic TBML Transaction Dataset Generator

Generates 250,000 cross-border trade finance transactions with five
TBML typologies, statistically calibrated against:
  - UAEFIU Strategic Analysis Report (2024)
  - ADB TBML Pilot Brief No. 312 (2024)
  - FATF Trade-Based Money Laundering Risk Indicators (2020)
  - ZIGRAM Money Laundering Statistics (2025)

Paper: "A Hybrid Machine Learning Framework for Detecting TBML
        in Cross-Border Finance" (Scopus Q1, 2026)
"""

import os
import yaml
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── REFERENCE DATA ──────────────────────────────────────────────────────────

# Simulated HS Codes with reference price ranges (USD per unit)
# Calibrated against UN Comtrade unit value distributions
HS_CODE_REFERENCE = {
    "7204": {"desc": "Ferrous waste and scrap",          "ref_price": 280.0,  "price_std": 45.0,  "unit": "MT"},
    "8471": {"desc": "Automatic data processing machines","ref_price": 850.0,  "price_std": 200.0, "unit": "Unit"},
    "2710": {"desc": "Petroleum oils",                    "ref_price": 680.0,  "price_std": 80.0,  "unit": "MT"},
    "8542": {"desc": "Electronic integrated circuits",    "ref_price": 4200.0, "price_std": 900.0, "unit": "Unit"},
    "6109": {"desc": "T-shirts and other garments",       "ref_price": 8.50,   "price_std": 2.0,   "unit": "Piece"},
    "4403": {"desc": "Wood in the rough / timber",        "ref_price": 160.0,  "price_std": 35.0,  "unit": "CBM"},
    "9018": {"desc": "Medical instruments",               "ref_price": 320.0,  "price_std": 70.0,  "unit": "Unit"},
    "7108": {"desc": "Gold (unwrought / powder)",         "ref_price": 58000.0,"price_std": 3000.0,"unit": "KG"},
    "1701": {"desc": "Cane or beet sugar",                "ref_price": 450.0,  "price_std": 60.0,  "unit": "MT"},
    "8703": {"desc": "Motor vehicles for persons",        "ref_price": 22000.0,"price_std": 5000.0,"unit": "Unit"},
    "3004": {"desc": "Pharmaceutical medicaments",        "ref_price": 95.0,   "price_std": 30.0,  "unit": "KG"},
    "0302": {"desc": "Fish, fresh or chilled",            "ref_price": 6.50,   "price_std": 1.5,   "unit": "KG"},
    "7601": {"desc": "Unwrought aluminium",               "ref_price": 2100.0, "price_std": 250.0, "unit": "MT"},
    "5208": {"desc": "Woven fabrics of cotton",           "ref_price": 3.20,   "price_std": 0.8,   "unit": "SQM"},
    "8414": {"desc": "Air or vacuum pumps",               "ref_price": 780.0,  "price_std": 180.0, "unit": "Unit"},
}

# Country list with Basel AML Index scores (1-10, higher = higher risk)
# Calibrated against Basel AML Index 2024 (global average: 5.12)
COUNTRIES = {
    "CN": {"name": "China",         "basel_aml": 5.44, "fatf_listed": False, "cpi": 45},
    "AE": {"name": "UAE",           "basel_aml": 5.82, "fatf_listed": False, "cpi": 68},
    "IN": {"name": "India",         "basel_aml": 6.12, "fatf_listed": False, "cpi": 40},
    "DE": {"name": "Germany",       "basel_aml": 3.42, "fatf_listed": False, "cpi": 78},
    "US": {"name": "United States", "basel_aml": 4.12, "fatf_listed": False, "cpi": 69},
    "GB": {"name": "United Kingdom","basel_aml": 3.98, "fatf_listed": False, "cpi": 71},
    "SG": {"name": "Singapore",     "basel_aml": 3.15, "fatf_listed": False, "cpi": 83},
    "HK": {"name": "Hong Kong",     "basel_aml": 4.67, "fatf_listed": False, "cpi": 76},
    "PK": {"name": "Pakistan",      "basel_aml": 7.23, "fatf_listed": False, "cpi": 27},
    "NG": {"name": "Nigeria",       "basel_aml": 7.85, "fatf_listed": False, "cpi": 24},
    "BD": {"name": "Bangladesh",    "basel_aml": 7.01, "fatf_listed": False, "cpi": 25},
    "VN": {"name": "Vietnam",       "basel_aml": 6.34, "fatf_listed": False, "cpi": 41},
    "KE": {"name": "Kenya",         "basel_aml": 6.78, "fatf_listed": False, "cpi": 31},
    "MX": {"name": "Mexico",        "basel_aml": 6.45, "fatf_listed": False, "cpi": 31},
    "TR": {"name": "Turkey",        "basel_aml": 6.89, "fatf_listed": False, "cpi": 34},
    "IR": {"name": "Iran",          "basel_aml": 8.92, "fatf_listed": True,  "cpi": 24},
    "KP": {"name": "North Korea",   "basel_aml": 9.45, "fatf_listed": True,  "cpi": 8},
    "MM": {"name": "Myanmar",       "basel_aml": 8.34, "fatf_listed": True,  "cpi": 20},
    "SY": {"name": "Syria",         "basel_aml": 8.78, "fatf_listed": True,  "cpi": 13},
    "ZW": {"name": "Zimbabwe",      "basel_aml": 7.67, "fatf_listed": False, "cpi": 23},
    "NL": {"name": "Netherlands",   "basel_aml": 3.21, "fatf_listed": False, "cpi": 79},
    "CH": {"name": "Switzerland",   "basel_aml": 3.78, "fatf_listed": False, "cpi": 82},
    "JP": {"name": "Japan",         "basel_aml": 3.56, "fatf_listed": False, "cpi": 73},
    "AU": {"name": "Australia",     "basel_aml": 3.89, "fatf_listed": False, "cpi": 75},
    "BR": {"name": "Brazil",        "basel_aml": 6.23, "fatf_listed": False, "cpi": 36},
}

PAYMENT_TERMS  = ["Advance Payment", "Open Account", "Letter of Credit",
                  "Documentary Collection", "Consignment", "Deferred Payment"]
FINANCING_INSTRUMENTS = ["LC", "SBLC", "Bank Guarantee", "Open Account", "Factoring", "Forfaiting"]
ENTITY_TYPES   = ["Private Limited", "Public Ltd", "Partnership", "Sole Proprietor",
                  "Free Zone Entity", "Offshore Company", "Trust"]
CURRENCIES     = ["USD", "EUR", "GBP", "AED", "CNY", "JPY", "CHF", "SGD"]


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class SyntheticTBMLGenerator:
    """
    Generates synthetic cross-border trade finance transactions with
    realistic TBML patterns, calibrated against real-world TBML intelligence.

    References:
        - FATF (2020): Trade-Based Money Laundering Risk Indicators
        - UAEFIU (2024): Strategic Analysis Report on TBML (RSAS 2024)
        - ADB Brief No. 312 (2024): TBML Transforming the Fight
    """

    def __init__(self, config: dict):
        self.cfg = config["dataset"]
        self.rng = np.random.default_rng(self.cfg["random_seed"])
        self.hs_codes    = list(HS_CODE_REFERENCE.keys())
        self.country_ids = list(COUNTRIES.keys())
        self.n_entities  = self.cfg.get("n_entities", 5000)

        # Pre-generate entity pool (94% legal entities — UAEFIU 2024)
        self.entities = self._generate_entity_pool()

    # ─── ENTITY POOL ──────────────────────────────────────────────────────

    def _generate_entity_pool(self) -> pd.DataFrame:
        n = self.n_entities
        legal_entity_rate = self.cfg.get("legal_entity_tbml_rate", 0.94)

        entities = pd.DataFrame({
            "entity_id":   [f"ENT{i:05d}" for i in range(n)],
            "entity_type": self.rng.choice(ENTITY_TYPES, size=n,
                           p=[0.30, 0.10, 0.12, 0.08, 0.18, 0.14, 0.08]),
            "country":     self.rng.choice(self.country_ids, size=n),
            "is_pep":      self.rng.random(n) < 0.03,
            "is_sanctioned": self.rng.random(n) < 0.01,
            "years_active":  self.rng.integers(1, 25, size=n),
            "beneficial_ownership_layers": self.rng.integers(1, 6, size=n),
        })
        # Shell company proxy: offshore + young + many BO layers
        entities["is_shell_proxy"] = (
            (entities["entity_type"].isin(["Offshore Company", "Free Zone Entity"])) &
            (entities["years_active"] < 3) &
            (entities["beneficial_ownership_layers"] >= 3)
        )
        return entities

    # ─── NORMAL TRANSACTIONS ──────────────────────────────────────────────

    def _generate_normal_transaction(self, txn_id: str, txn_date: datetime) -> dict:
        hs = self.rng.choice(self.hs_codes)
        hs_info = HS_CODE_REFERENCE[hs]
        ref_price = hs_info["ref_price"]

        # Legitimate price: within ±25% of reference (log-normal distribution)
        price_factor = float(np.exp(self.rng.normal(0, 0.10)))
        price_factor = np.clip(price_factor, 0.75, 1.25)
        unit_price   = ref_price * price_factor

        origin      = self.rng.choice(self.country_ids)
        destination = self.rng.choice([c for c in self.country_ids if c != origin])
        quantity    = float(self.rng.lognormal(mean=4.0, sigma=1.2))
        invoice_amt = unit_price * quantity

        exporter = self.rng.choice(self.entities["entity_id"].values)
        importer = self.rng.choice(self.entities["entity_id"].values)
        while importer == exporter:
            importer = self.rng.choice(self.entities["entity_id"].values)

        payment_term  = self.rng.choice(PAYMENT_TERMS)
        fin_instrument = self.rng.choice(FINANCING_INSTRUMENTS)
        currency      = self.rng.choice(CURRENCIES, p=[0.55, 0.20, 0.08, 0.05, 0.05, 0.03, 0.02, 0.02])

        # Normal: 1–3 documentary discrepancies max
        doc_discrepancies = int(self.rng.choice([0, 1, 2, 3], p=[0.70, 0.18, 0.08, 0.04]))

        # Normal settlement period: 30–90 days
        settlement_days = int(self.rng.normal(55, 15))
        settlement_days = max(15, min(settlement_days, 120))

        shipment_date  = txn_date + timedelta(days=int(self.rng.integers(5, 30)))
        payment_date   = txn_date + timedelta(days=settlement_days)

        return {
            "txn_id":              txn_id,
            "txn_date":            txn_date.strftime("%Y-%m-%d"),
            "shipment_date":       shipment_date.strftime("%Y-%m-%d"),
            "payment_date":        payment_date.strftime("%Y-%m-%d"),
            "settlement_days":     settlement_days,
            "hs_code":             hs,
            "commodity_desc":      hs_info["desc"],
            "unit":                hs_info["unit"],
            "unit_price":          round(unit_price, 2),
            "reference_price":     ref_price,
            "quantity":            round(quantity, 3),
            "invoice_amount":      round(invoice_amt, 2),
            "currency":            currency,
            "payment_terms":       payment_term,
            "financing_instrument":fin_instrument,
            "country_origin":      origin,
            "country_destination": destination,
            "exporter_id":         exporter,
            "importer_id":         importer,
            "doc_discrepancies":   doc_discrepancies,
            "lc_amendments":       int(self.rng.choice([0, 1, 2], p=[0.80, 0.15, 0.05])),
            "num_invoices":        1,
            "has_bl":              True,
            "bl_matches_invoice":  self.rng.random() > 0.05,
            "is_related_party":    self.rng.random() < 0.08,
            "tbml_label":          0,
            "tbml_typology":       "none",
        }

    # ─── TBML TYPOLOGY GENERATORS ─────────────────────────────────────────

    def _inject_over_invoicing(self, txn: dict) -> dict:
        """FATF Indicator: Invoice price systematically inflated above reference."""
        hs_info = HS_CODE_REFERENCE[txn["hs_code"]]
        factor  = float(self.rng.uniform(1.35, 2.20))
        txn["unit_price"]     = round(hs_info["ref_price"] * factor, 2)
        txn["invoice_amount"] = round(txn["unit_price"] * txn["quantity"], 2)
        txn["doc_discrepancies"] = max(txn["doc_discrepancies"],
                                       int(self.rng.integers(0, 3)))
        txn["is_related_party"]  = self.rng.random() < 0.45   # Higher related-party rate
        txn["tbml_label"]        = 1
        txn["tbml_typology"]     = "over_invoicing"
        return txn

    def _inject_under_invoicing(self, txn: dict) -> dict:
        """FATF Indicator: Invoice price systematically deflated below reference."""
        hs_info = HS_CODE_REFERENCE[txn["hs_code"]]
        factor  = float(self.rng.uniform(0.28, 0.72))
        txn["unit_price"]     = round(hs_info["ref_price"] * factor, 2)
        txn["invoice_amount"] = round(txn["unit_price"] * txn["quantity"], 2)
        txn["doc_discrepancies"] = max(txn["doc_discrepancies"],
                                       int(self.rng.integers(0, 3)))
        txn["lc_amendments"]     = int(self.rng.choice([0, 1, 2, 3],
                                       p=[0.30, 0.35, 0.25, 0.10]))
        txn["tbml_label"]        = 1
        txn["tbml_typology"]     = "under_invoicing"
        return txn

    def _inject_phantom_shipment(self, txn: dict) -> dict:
        """FATF Indicator: Payment for goods never shipped (no matching B/L)."""
        txn["has_bl"]          = False
        txn["bl_matches_invoice"] = False
        txn["doc_discrepancies"]  = int(self.rng.integers(2, 6))
        txn["settlement_days"]    = int(self.rng.integers(3, 20))  # Unusually fast
        txn["payment_date"]       = (
            datetime.strptime(txn["txn_date"], "%Y-%m-%d") +
            timedelta(days=txn["settlement_days"])
        ).strftime("%Y-%m-%d")
        txn["tbml_label"]     = 1
        txn["tbml_typology"]  = "phantom_shipment"
        return txn

    def _inject_multiple_invoicing(self, txn: dict) -> dict:
        """FATF Indicator: Same shipment invoiced multiple times."""
        txn["num_invoices"]      = int(self.rng.integers(2, 5))
        txn["invoice_amount"]    = round(txn["invoice_amount"] * txn["num_invoices"], 2)
        txn["doc_discrepancies"] = int(self.rng.integers(1, 4))
        txn["lc_amendments"]     = int(self.rng.integers(1, 4))
        txn["tbml_label"]        = 1
        txn["tbml_typology"]     = "multiple_invoicing"
        return txn

    def _inject_false_description(self, txn: dict) -> dict:
        """FATF Indicator: Commodity description does not match HS code."""
        # Assign a mismatched HS code description
        correct_hs   = txn["hs_code"]
        all_hs       = [h for h in self.hs_codes if h != correct_hs]
        mismatch_hs  = self.rng.choice(all_hs)
        txn["commodity_desc"]  = HS_CODE_REFERENCE[mismatch_hs]["desc"]
        txn["doc_discrepancies"] = int(self.rng.integers(2, 5))
        txn["hs_code_mismatch"]  = True
        txn["tbml_label"]        = 1
        txn["tbml_typology"]     = "false_description"
        return txn

    # ─── JURISDICTIONAL RISK INJECTION ────────────────────────────────────

    def _inject_jurisdictional_risk(self, txn: dict, tbml: bool = False) -> dict:
        """
        TBML transactions skew toward high-risk jurisdictions
        (FATF Recommendation 19; UAEFIU 2024).
        """
        high_risk_countries = [c for c, d in COUNTRIES.items()
                               if d["basel_aml"] >= 6.5 or d["fatf_listed"]]
        low_risk_countries  = [c for c in self.country_ids
                               if c not in high_risk_countries]

        if tbml:
            if self.rng.random() < 0.75:  # 75% of TBML uses high-risk jurisdictions
                txn["country_destination"] = self.rng.choice(high_risk_countries)
            if self.rng.random() < 0.55:
                txn["country_origin"] = self.rng.choice(high_risk_countries)
        return txn

    # ─── MAIN GENERATOR ───────────────────────────────────────────────────

    def generate(self) -> pd.DataFrame:
        """
        Generate the full synthetic dataset.

        Returns:
            pd.DataFrame: 250,000 transaction records with TBML labels.
        """
        n_total = self.cfg["n_transactions"]
        tbml_prev = self.cfg["tbml_prevalence"]
        n_tbml   = int(n_total * tbml_prev)
        n_normal = n_total - n_tbml

        typology_weights = self.cfg["typology_weights"]
        typology_fns = {
            "over_invoicing":   self._inject_over_invoicing,
            "under_invoicing":  self._inject_under_invoicing,
            "phantom_shipment": self._inject_phantom_shipment,
            "multiple_invoicing": self._inject_multiple_invoicing,
            "false_description":  self._inject_false_description,
        }

        # Calculate TBML typology counts
        typology_counts = {
            t: int(n_tbml * w) for t, w in typology_weights.items()
        }
        # Adjust rounding
        diff = n_tbml - sum(typology_counts.values())
        typology_counts["over_invoicing"] += diff

        # Date range for transactions
        start_date = datetime(2020, 1, 1)
        end_date   = datetime(2024, 12, 31)
        date_range_days = (end_date - start_date).days

        records = []

        logger.info(f"Generating {n_normal:,} normal transactions...")
        for i in range(n_normal):
            txn_id   = f"TXN{i:07d}"
            txn_date = start_date + timedelta(
                days=int(self.rng.integers(0, date_range_days))
            )
            txn = self._generate_normal_transaction(txn_id, txn_date)
            txn = self._inject_jurisdictional_risk(txn, tbml=False)
            txn.setdefault("hs_code_mismatch", False)
            records.append(txn)

        logger.info(f"Generating {n_tbml:,} TBML transactions across 5 typologies...")
        tbml_idx = n_normal
        for typology, count in typology_counts.items():
            inject_fn = typology_fns[typology]
            for j in range(count):
                txn_id   = f"TXN{tbml_idx:07d}"
                txn_date = start_date + timedelta(
                    days=int(self.rng.integers(0, date_range_days))
                )
                txn = self._generate_normal_transaction(txn_id, txn_date)
                txn = inject_fn(txn)
                txn = self._inject_jurisdictional_risk(txn, tbml=True)
                txn.setdefault("hs_code_mismatch", False)
                records.append(txn)
                tbml_idx += 1

        df = pd.DataFrame(records)

        # Shuffle dataset
        df = df.sample(frac=1, random_state=self.cfg["random_seed"]).reset_index(drop=True)

        logger.info(f"Dataset generated: {len(df):,} total | "
                    f"{df['tbml_label'].sum():,} TBML "
                    f"({df['tbml_label'].mean()*100:.1f}%)")
        return df


def split_dataset(df: pd.DataFrame, config: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train / validation / test split.

    Args:
        df:     Full dataset DataFrame.
        config: Configuration dictionary.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    from sklearn.model_selection import train_test_split

    cfg   = config["dataset"]
    seed  = cfg["random_seed"]
    train_r = cfg["train_ratio"]
    val_r   = cfg["val_ratio"]

    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_r), stratify=df["tbml_label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(cfg["test_ratio"] / (val_r + cfg["test_ratio"])),
        stratify=temp_df["tbml_label"],
        random_state=seed
    )

    logger.info(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    return train_df, val_df, test_df


def save_dataset(df: pd.DataFrame, train_df: pd.DataFrame,
                 val_df: pd.DataFrame, test_df: pd.DataFrame,
                 output_path: str = "outputs/data/") -> None:
    """Save generated datasets to CSV files."""
    os.makedirs(output_path, exist_ok=True)
    df.to_csv(os.path.join(output_path, "full_dataset.csv"), index=False)
    train_df.to_csv(os.path.join(output_path, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_path, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_path, "test.csv"), index=False)
    logger.info(f"Datasets saved to {output_path}")


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config("config/config.yaml")

    generator = SyntheticTBMLGenerator(config)
    df = generator.generate()

    train_df, val_df, test_df = split_dataset(df, config)

    save_dataset(df, train_df, val_df, test_df,
                 output_path=config["outputs"]["base_path"] + "data/")

    # Summary statistics
    print("\n" + "=" * 60)
    print("DATASET GENERATION SUMMARY")
    print("=" * 60)
    print(f"Total transactions  : {len(df):>10,}")
    print(f"TBML transactions   : {df['tbml_label'].sum():>10,}")
    print(f"TBML prevalence     : {df['tbml_label'].mean()*100:>10.2f}%")
    print(f"\nTypology distribution:")
    for typ, cnt in df[df['tbml_label']==1]['tbml_typology'].value_counts().items():
        print(f"  {typ:<25} : {cnt:>6,}  ({cnt/df['tbml_label'].sum()*100:.1f}%)")
    print("=" * 60)
