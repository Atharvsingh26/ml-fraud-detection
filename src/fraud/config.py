"""Shared constants, feature definitions, and reference test scenarios."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "transactions.csv"

MERCHANT_CATEGORIES: list[str] = [
    "Grocery",
    "Electronics",
    "Travel",
    "Online_Retail",
    "Crypto_Exchange",
    "Fuel",
    "Dining",
    "Luxury_Goods",
]

CHANNELS: list[str] = [
    "Chip_POS",
    "Contactless",
    "Online_Web",
    "Mobile_App",
    "ATM",
]

NUMERIC_FEATURES: list[str] = [
    "amount_usd",
    "hour_of_day",
    "country_risk_score",
    "distance_from_home_km",
    "tx_count_last_1h",
    "amount_vs_user_avg_ratio",
    "card_present",
    "device_trust_score",
]

CATEGORICAL_FEATURES: list[str] = [
    "merchant_category",
    "channel",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RISK_TIERS: list[str] = [
    "CRITICAL - Block",
    "HIGH - Step-Up OTP",
    "MEDIUM - Monitor",
    "LOW - Approve",
]

DEFAULT_THRESHOLD: float = 0.50
CRITICAL_THRESHOLD_PCT: float = 80.0
MONITOR_THRESHOLD_PCT: float = 25.0

SAMPLE_SCENARIOS: dict[str, dict[str, Any]] = {
    "Normal Local Grocery": {
        "amount_usd": 54.0,
        "hour_of_day": 14,
        "merchant_category": "Grocery",
        "channel": "Contactless",
        "country_risk_score": 0.08,
        "distance_from_home_km": 4.2,
        "tx_count_last_1h": 1,
        "amount_vs_user_avg_ratio": 1.1,
        "card_present": 1,
        "device_trust_score": 0.92,
    },
    "High-Velocity Online Attack": {
        "amount_usd": 1480.0,
        "hour_of_day": 2,
        "merchant_category": "Electronics",
        "channel": "Online_Web",
        "country_risk_score": 0.68,
        "distance_from_home_km": 320.0,
        "tx_count_last_1h": 7,
        "amount_vs_user_avg_ratio": 5.4,
        "card_present": 0,
        "device_trust_score": 0.18,
    },
    "Foreign Impossible-Travel Burst": {
        "amount_usd": 2150.0,
        "hour_of_day": 23,
        "merchant_category": "Luxury_Goods",
        "channel": "Online_Web",
        "country_risk_score": 0.89,
        "distance_from_home_km": 2800.0,
        "tx_count_last_1h": 5,
        "amount_vs_user_avg_ratio": 6.8,
        "card_present": 0,
        "device_trust_score": 0.12,
    },
}
