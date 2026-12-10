"""Leakage-free feature engineering shared by training and batch/live scoring.

Every feature produced here uses only information available at transaction
authorization time (zero future leakage).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


EARTH_RADIUS_KM = 6371.0088

MERCHANT_CATEGORIES = [
    "grocery_pos",
    "gas_transport",
    "home",
    "shopping_pos",
    "kids_pets",
    "shopping_net",
    "entertainment",
    "food_dining",
    "personal_care",
    "health_fitness",
    "misc_pos",
    "misc_net",
    "grocery_net",
    "travel",
]

NUMERIC_FEATURES = [
    "amt",
    "amt_log",
    "trans_hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "geo_distance_km",
    "city_pop_log",
    "cardholder_age",
    "tx_count_1h",
    "tx_count_24h",
    "time_since_last_tx_min",
    "amt_to_card_avg_ratio",
    "amt_to_cat_avg_ratio",
]

CATEGORICAL_FEATURES = [
    "category",
    "gender",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "amt": "Transaction Amount ($)",
    "amt_log": "Log Transaction Amount",
    "trans_hour": "Hour of Day (0-23)",
    "day_of_week": "Day of Week",
    "is_weekend": "Weekend Flag",
    "is_night": "Late-Night Window (00:00-05:59)",
    "geo_distance_km": "Cardholder-to-Merchant Distance (km)",
    "city_pop_log": "City Population (Log Scale)",
    "cardholder_age": "Cardholder Age",
    "tx_count_1h": "1-Hour Card Velocity",
    "tx_count_24h": "24-Hour Card Velocity",
    "time_since_last_tx_min": "Minutes Since Prior Transaction",
    "amt_to_card_avg_ratio": "Amount vs. Cardholder Average",
    "amt_to_cat_avg_ratio": "Amount vs. Category Average",
    "category": "Merchant Category",
    "gender": "Cardholder Gender",
}


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Compute great-circle distance in kilometers between two coordinate pairs."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return EARTH_RADIUS_KM * c


def compute_category_baselines(df: pd.DataFrame) -> dict[str, float]:
    """Compute per-category mean transaction amount on training data only."""
    means = df.groupby("category")["amt"].mean().to_dict()
    global_mean = float(df["amt"].mean()) if len(df) > 0 else 70.0
    baselines = {str(k): float(v) for k, v in means.items()}
    baselines["__global__"] = global_mean
    return baselines


def engineer_sparkov_features(
    raw_df: pd.DataFrame,
    category_baselines: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Engineer strictly causal features from a Sparkov dataframe.

    If `raw_df` spans train + test concatenated chronologically, cardholder
    velocity and expanding averages carry seamlessly into the test window without
    any future leakage.
    """
    df = raw_df.copy()

    # Parse timestamps
    if "unix_time" not in df.columns or df["unix_time"].isna().any():
        dt = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
        df["unix_time"] = dt.astype("int64") // 10**9
    else:
        dt = pd.to_datetime(df["unix_time"], unit="s", utc=True).dt.tz_localize(None)

    df["_dt"] = dt
    df["_orig_idx"] = np.arange(len(df))

    # Sort strictly chronologically per card for causal rolling stats
    df = df.sort_values(["cc_num", "unix_time", "_orig_idx"], kind="mergesort").reset_index(drop=True)

    # 1. Temporal features
    df["trans_hour"] = df["_dt"].dt.hour.astype(int)
    df["day_of_week"] = df["_dt"].dt.dayofweek.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = ((df["trans_hour"] >= 0) & (df["trans_hour"] <= 5)).astype(int)

    # 2. Cardholder age at transaction time
    dob_dt = pd.to_datetime(df["dob"], errors="coerce")
    age_years = (df["_dt"] - dob_dt).dt.days / 365.25
    df["cardholder_age"] = age_years.fillna(40.0).clip(18.0, 100.0).round(1)

    # 3. Geospatial & demographic scale
    df["geo_distance_km"] = np.round(
        haversine_km(
            df["lat"].to_numpy(dtype=float),
            df["long"].to_numpy(dtype=float),
            df["merch_lat"].to_numpy(dtype=float),
            df["merch_long"].to_numpy(dtype=float),
        ),
        3,
    )
    df["city_pop_log"] = np.log1p(df["city_pop"].clip(lower=0).to_numpy(dtype=float))

    # 4. Monetary transforms & category baseline
    df["amt"] = df["amt"].astype(float).clip(lower=0.0)
    df["amt_log"] = np.log1p(df["amt"].to_numpy(dtype=float))

    if category_baselines is None:
        category_baselines = compute_category_baselines(df)

    global_mean = float(category_baselines.get("__global__", 70.0))
    cat_means = df["category"].map(category_baselines).fillna(global_mean).to_numpy(dtype=float)
    df["amt_to_cat_avg_ratio"] = np.round(df["amt"].to_numpy(dtype=float) / np.maximum(cat_means, 1.0), 4)

    # 5. Strictly causal cardholder behavioral velocity & expanding amount average
    unix_arr = df["unix_time"].to_numpy(dtype=np.int64)
    amt_arr = df["amt"].to_numpy(dtype=float)
    cc_arr = df["cc_num"].to_numpy()

    n = len(df)
    tx_1h = np.zeros(n, dtype=np.int32)
    tx_24h = np.zeros(n, dtype=np.int32)
    gap_min = np.full(n, 720.0, dtype=np.float64)
    card_ratio = np.ones(n, dtype=np.float64)

    # Identify contiguous card segments since df is sorted by cc_num
    change_idx = np.flatnonzero(cc_arr[1:] != cc_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    for s, e in zip(starts, ends):
        ts = unix_arr[s:e]
        amts = amt_arr[s:e]
        m = e - s
        if m == 0:
            continue

        # Prior counts in 1h and 24h windows using binary search (strictly prior < t)
        idx_1h = np.searchsorted(ts, ts - 3600, side="left")
        idx_24h = np.searchsorted(ts, ts - 86400, side="left")
        pos = np.arange(m, dtype=np.int32)
        tx_1h[s:e] = pos - idx_1h
        tx_24h[s:e] = pos - idx_24h

        # Gap in minutes since previous transaction on this card
        if m > 1:
            diffs = (ts[1:] - ts[:-1]) / 60.0
            gap_min[s + 1 : e] = np.clip(diffs, 0.0, 43200.0)

        # Prior expanding mean amount ratio
        if m > 1:
            cum_amt = np.cumsum(amts[:-1])
            counts = np.arange(1, m, dtype=np.float64)
            prior_mean = cum_amt / counts
            card_ratio[s + 1 : e] = amts[1:] / np.maximum(prior_mean, 1.0)
        card_ratio[s] = amts[0] / max(float(cat_means[s]), 1.0)

    df["tx_count_1h"] = tx_1h
    df["tx_count_24h"] = tx_24h
    df["time_since_last_tx_min"] = np.round(gap_min, 2)
    df["amt_to_card_avg_ratio"] = np.round(np.clip(card_ratio, 0.0, 200.0), 4)

    # Restore original row order
    df = df.sort_values("_orig_idx", kind="mergesort").drop(columns=["_dt", "_orig_idx"]).reset_index(drop=True)
    return df, category_baselines


def build_single_feature_row(
    payload: dict[str, Any],
    category_baselines: dict[str, float],
) -> pd.DataFrame:
    """Transform a single live API transaction payload into model feature row."""
    amt = float(payload["amt"])
    trans_hour = int(payload["trans_hour"])
    day_of_week = int(payload["day_of_week"])
    is_weekend = 1 if day_of_week >= 5 else 0
    is_night = 1 if 0 <= trans_hour <= 5 else 0

    if payload.get("geo_distance_km") is not None:
        geo_distance_km = float(payload["geo_distance_km"])
    else:
        geo_distance_km = float(
            haversine_km(
                float(payload.get("lat", 40.7128)),
                float(payload.get("long", -74.0060)),
                float(payload.get("merch_lat", 40.7128)),
                float(payload.get("merch_long", -74.0060)),
            )
        )

    city_pop = max(float(payload.get("city_pop", 50000)), 0.0)
    category = str(payload["category"])
    global_mean = float(category_baselines.get("__global__", 70.0))
    cat_mean = max(float(category_baselines.get(category, global_mean)), 1.0)

    card_avg_amt = payload.get("card_avg_amt")
    if card_avg_amt is not None and float(card_avg_amt) > 0:
        amt_to_card_avg_ratio = amt / float(card_avg_amt)
    elif payload.get("amt_to_card_avg_ratio") is not None:
        amt_to_card_avg_ratio = float(payload["amt_to_card_avg_ratio"])
    else:
        amt_to_card_avg_ratio = amt / cat_mean

    row = {
        "amt": amt,
        "amt_log": float(np.log1p(max(amt, 0.0))),
        "trans_hour": trans_hour,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "geo_distance_km": round(geo_distance_km, 3),
        "city_pop_log": float(np.log1p(city_pop)),
        "cardholder_age": float(payload.get("cardholder_age", 38.0)),
        "tx_count_1h": int(payload.get("tx_count_1h", 0)),
        "tx_count_24h": int(payload.get("tx_count_24h", 1)),
        "time_since_last_tx_min": float(payload.get("time_since_last_tx_min", 180.0)),
        "amt_to_card_avg_ratio": round(min(max(amt_to_card_avg_ratio, 0.0), 200.0), 4),
        "amt_to_cat_avg_ratio": round(amt / cat_mean, 4),
        "category": category,
        "gender": str(payload.get("gender", "M")),
    }
    return pd.DataFrame([row], columns=MODEL_FEATURES)
