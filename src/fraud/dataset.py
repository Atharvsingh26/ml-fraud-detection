"""Synthetic payment transaction dataset generator with overlapping risk profiles."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CHANNELS, DEFAULT_DATASET_PATH, MERCHANT_CATEGORIES


def generate_transactions(
    n_samples: int = 5000,
    fraud_rate: float = 0.025,
    random_state: int = 42,
) -> pd.DataFrame:
    """Build a deterministic imbalanced transaction dataset with four fraud patterns."""
    rng = np.random.default_rng(random_state)
    n_fraud = max(1, int(round(n_samples * fraud_rate)))
    n_legit = n_samples - n_fraud

    legit_amount = np.clip(rng.lognormal(mean=4.05, sigma=0.82, size=n_legit), 2.5, 2800.0)
    hour_weights = np.array([
        0.015, 0.010, 0.008, 0.008, 0.010, 0.018, 0.032, 0.048,
        0.060, 0.066, 0.068, 0.072, 0.075, 0.070, 0.064, 0.062,
        0.066, 0.068, 0.062, 0.048, 0.034, 0.022, 0.014, 0.010,
    ])
    hour_weights /= hour_weights.sum()

    legit_hour = rng.choice(np.arange(24), size=n_legit, p=hour_weights)
    legit_cat = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_legit,
        p=[0.24, 0.10, 0.09, 0.22, 0.02, 0.13, 0.16, 0.04],
    )
    legit_chan = rng.choice(CHANNELS, size=n_legit, p=[0.28, 0.24, 0.24, 0.18, 0.06])
    legit_country_risk = np.clip(rng.beta(a=1.4, b=8.0, size=n_legit), 0.01, 0.85)
    legit_dist = np.clip(rng.exponential(scale=18.0, size=n_legit), 0.2, 650.0)
    legit_velocity = np.clip(rng.poisson(lam=1.05, size=n_legit) + 1, 1, 8)
    legit_ratio = np.clip(rng.lognormal(mean=0.0, sigma=0.45, size=n_legit), 0.2, 4.5)
    legit_card_present = np.where(
        np.isin(legit_chan, ["Chip_POS", "Contactless", "ATM"]),
        1,
        rng.choice([0, 1], size=n_legit, p=[0.95, 0.05]),
    )
    legit_device_trust = np.clip(rng.beta(a=7.5, b=1.8, size=n_legit), 0.15, 0.99)

    # Inject borderline legitimate outliers (e.g., travelers, late-night electronics buyers)
    borderline_n = int(n_legit * 0.032)
    legit_amount[:borderline_n] = rng.uniform(420.0, 2200.0, size=borderline_n)
    legit_dist[:borderline_n] = rng.uniform(160.0, 1400.0, size=borderline_n)
    legit_country_risk[:borderline_n] = rng.uniform(0.32, 0.80, size=borderline_n)
    legit_ratio[:borderline_n] = rng.uniform(2.0, 5.8, size=borderline_n)
    legit_device_trust[:borderline_n] = rng.uniform(0.22, 0.65, size=borderline_n)
    legit_velocity[:borderline_n] = rng.integers(3, 8, size=borderline_n)
    legit_card_present[:borderline_n] = rng.choice([0, 1], size=borderline_n, p=[0.75, 0.25])

    # Fraud modes: 0=high-value CNP, 1=foreign travel, 2=card-testing velocity, 3=low-value mimicry
    f_mode = rng.choice([0, 1, 2, 3], size=n_fraud, p=[0.34, 0.28, 0.22, 0.16])
    fraud_amount = np.select(
        [f_mode == 0, f_mode == 1, f_mode == 2],
        [
            rng.uniform(480.0, 3800.0, size=n_fraud),
            rng.uniform(320.0, 2600.0, size=n_fraud),
            rng.uniform(95.0, 1100.0, size=n_fraud),
        ],
        default=rng.uniform(60.0, 480.0, size=n_fraud),
    )
    fraud_hour = np.where(
        f_mode == 0,
        rng.choice([0, 1, 2, 3, 4, 22, 23], size=n_fraud),
        rng.choice(np.arange(24), size=n_fraud),
    )
    fraud_cat = np.select(
        [f_mode == 0, f_mode == 1, f_mode == 2],
        [
            rng.choice(["Online_Retail", "Electronics", "Luxury_Goods"], size=n_fraud),
            rng.choice(["Travel", "Luxury_Goods", "Electronics"], size=n_fraud),
            rng.choice(["Crypto_Exchange", "Online_Retail", "Electronics"], size=n_fraud),
        ],
        default=rng.choice(["Grocery", "Online_Retail", "Dining", "Fuel"], size=n_fraud),
    )
    fraud_chan = np.select(
        [f_mode == 1, f_mode == 3],
        [
            rng.choice(["Online_Web", "ATM", "Chip_POS"], size=n_fraud, p=[0.55, 0.25, 0.20]),
            rng.choice(["Contactless", "Online_Web", "Mobile_App"], size=n_fraud, p=[0.35, 0.40, 0.25]),
        ],
        default=rng.choice(["Online_Web", "Mobile_App"], size=n_fraud, p=[0.72, 0.28]),
    )
    fraud_country_risk = np.clip(
        np.select(
            [f_mode == 1, f_mode == 3],
            [rng.uniform(0.55, 0.96, size=n_fraud), rng.uniform(0.18, 0.58, size=n_fraud)],
            default=rng.uniform(0.28, 0.85, size=n_fraud),
        ),
        0.05,
        0.99,
    )
    fraud_dist = np.clip(
        np.select(
            [f_mode == 1, f_mode == 3],
            [
                rng.uniform(350.0, 4400.0, size=n_fraud),
                rng.exponential(scale=85.0, size=n_fraud) + 8.0,
            ],
            default=rng.exponential(scale=220.0, size=n_fraud) + 30.0,
        ),
        5.0,
        5500.0,
    )
    fraud_velocity = np.clip(
        np.select(
            [f_mode == 2, f_mode == 3],
            [rng.integers(4, 13, size=n_fraud), rng.integers(1, 6, size=n_fraud)],
            default=rng.integers(2, 8, size=n_fraud),
        ),
        1,
        15,
    )
    fraud_ratio = np.clip(
        np.where(f_mode == 3, rng.uniform(1.1, 3.8, size=n_fraud), rng.uniform(1.8, 8.8, size=n_fraud)),
        0.9,
        12.0,
    )
    fraud_card_present = np.where(
        np.isin(fraud_chan, ["Online_Web", "Mobile_App"]),
        0,
        rng.choice([0, 1], size=n_fraud, p=[0.5, 0.5]),
    )
    fraud_device_trust = np.clip(
        np.where(f_mode == 3, rng.uniform(0.32, 0.80, size=n_fraud), rng.beta(a=2.0, b=4.0, size=n_fraud)),
        0.03,
        0.85,
    )

    df_legit = pd.DataFrame({
        "amount_usd": np.round(legit_amount, 2),
        "hour_of_day": legit_hour.astype(int),
        "merchant_category": legit_cat,
        "channel": legit_chan,
        "country_risk_score": np.round(legit_country_risk, 3),
        "distance_from_home_km": np.round(legit_dist, 1),
        "tx_count_last_1h": legit_velocity.astype(int),
        "amount_vs_user_avg_ratio": np.round(legit_ratio, 2),
        "card_present": legit_card_present.astype(int),
        "device_trust_score": np.round(legit_device_trust, 3),
        "is_fraud": 0,
    })
    df_fraud = pd.DataFrame({
        "amount_usd": np.round(fraud_amount, 2),
        "hour_of_day": fraud_hour.astype(int),
        "merchant_category": fraud_cat,
        "channel": fraud_chan,
        "country_risk_score": np.round(fraud_country_risk, 3),
        "distance_from_home_km": np.round(fraud_dist, 1),
        "tx_count_last_1h": fraud_velocity.astype(int),
        "amount_vs_user_avg_ratio": np.round(fraud_ratio, 2),
        "card_present": fraud_card_present.astype(int),
        "device_trust_score": np.round(fraud_device_trust, 3),
        "is_fraud": 1,
    })

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    base_ts = dt.datetime(2026, 11, 29, 0, 0, 0)
    offsets = np.sort(rng.integers(0, 30 * 24 * 60, size=n_samples))
    timestamps = [
        (base_ts + dt.timedelta(minutes=int(off)))
        .replace(hour=int(df.loc[i, "hour_of_day"]))
        .strftime("%Y-%m-%d %H:%M:%S")
        for i, off in enumerate(offsets)
    ]
    df.insert(0, "timestamp", timestamps)
    df.insert(0, "transaction_id", [f"TX-{100001 + i}" for i in range(n_samples)])
    return df


def ensure_dataset(path: Path = DEFAULT_DATASET_PATH, force: bool = False) -> Path:
    """Ensure the benchmark CSV exists on disk and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.exists():
        df = generate_transactions(n_samples=5000, fraud_rate=0.025, random_state=42)
        df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    output_path = ensure_dataset(force=True)
    data = pd.read_csv(output_path)
    print(
        f"Saved {len(data):,} transactions to {output_path} "
        f"(fraud={int(data['is_fraud'].sum())}, rate={data['is_fraud'].mean() * 100:.2f}%)"
    )
