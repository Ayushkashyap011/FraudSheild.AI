"""Deterministic policy and decision layer layered on top of ML risk scores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PolicyDecision:
    decision: str  # APPROVE | CHALLENGE | BLOCK
    risk_band: str  # Low | Medium | High | Critical
    reasons: list[str]


def evaluate_policy(
    probability: float,
    features: dict[str, Any],
    review_threshold: float = 0.30,
    block_threshold: float = 0.70,
) -> PolicyDecision:
    """Translate raw fraud probability + behavioral context into an operational verdict."""
    reasons: list[str] = []

    amt = float(features.get("amt", 0.0))
    trans_hour = int(features.get("trans_hour", 12))
    geo_dist = float(features.get("geo_distance_km", 0.0))
    tx_1h = int(features.get("tx_count_1h", 0))
    amt_card_ratio = float(features.get("amt_to_card_avg_ratio", 1.0))
    amt_cat_ratio = float(features.get("amt_to_cat_avg_ratio", 1.0))
    category = str(features.get("category", ""))

    if probability >= 0.85:
        risk_band = "Critical"
    elif probability >= block_threshold:
        risk_band = "High"
    elif probability >= review_threshold:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    if probability >= block_threshold:
        decision = "BLOCK"
        reasons.append(f"ML risk score ({probability*100:.1f}%) exceeded auto-block threshold ({block_threshold*100:.0f}%)")
    elif probability >= 0.55 and tx_1h >= 5 and geo_dist >= 80:
        decision = "BLOCK"
        risk_band = "High"
        reasons.append("Compound velocity + geospatial distance velocity rule triggered auto-block")
    elif probability >= review_threshold:
        decision = "CHALLENGE"
        reasons.append(f"ML risk score ({probability*100:.1f}%) requires 3DS / step-up verification")
    else:
        decision = "APPROVE"
        reasons.append("Transaction falls within low-risk behavioral baseline")

    if 0 <= trans_hour <= 5:
        reasons.append(f"Late-night authorization window ({trans_hour:02d}:00)")
    if tx_1h >= 3:
        reasons.append(f"Elevated 1-hour velocity ({tx_1h} prior card txns)")
    if geo_dist >= 80.0:
        reasons.append(f"High cardholder-to-merchant distance ({geo_dist:.1f} km)")
    if amt_card_ratio >= 3.0:
        reasons.append(f"Amount is {amt_card_ratio:.1f}x cardholder historical average")
    elif amt_cat_ratio >= 3.5:
        reasons.append(f"Amount (${amt:,.2f}) is {amt_cat_ratio:.1f}x {category} baseline")

    return PolicyDecision(decision=decision, risk_band=risk_band, reasons=reasons)
