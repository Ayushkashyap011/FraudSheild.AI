"""Pydantic v2 request and response schemas for FraudShield AI."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class TransactionScoreRequest(BaseModel):
    transaction_id: str | None = Field(default=None, max_length=64)
    merchant_name: str = Field(default="Online Retail Merchant", max_length=160)
    category: str = Field(default="shopping_net", max_length=64)
    amt: float = Field(..., gt=0, le=1_000_000)
    trans_hour: int = Field(default=14, ge=0, le=23)
    day_of_week: int = Field(default=2, ge=0, le=6)
    geo_distance_km: float | None = Field(default=None, ge=0, le=20_000)
    lat: float | None = Field(default=None, ge=-90, le=90)
    long: float | None = Field(default=None, ge=-180, le=180)
    merch_lat: float | None = Field(default=None, ge=-90, le=90)
    merch_long: float | None = Field(default=None, ge=-180, le=180)
    city: str = Field(default="New York", max_length=100)
    state: str = Field(default="NY", max_length=32)
    city_pop: int = Field(default=85000, ge=0, le=50_000_000)
    cardholder_age: float = Field(default=38.0, ge=18, le=100)
    gender: Literal["M", "F"] = "M"
    tx_count_1h: int = Field(default=0, ge=0, le=500)
    tx_count_24h: int = Field(default=1, ge=0, le=2000)
    time_since_last_tx_min: float = Field(default=180.0, ge=0, le=100_000)
    amt_to_card_avg_ratio: float | None = Field(default=None, ge=0, le=500)
    card_avg_amt: float | None = Field(default=None, gt=0, le=500_000)
    persist: bool = True


class ShapDriver(BaseModel):
    feature: str
    label: str
    value: Any
    shap_value: float
    impact: Literal["increases_risk", "decreases_risk"]


class TransactionScoreResponse(BaseModel):
    id: int | None = None
    transaction_id: str
    merchant_name: str
    category: str
    amt: float
    fraud_probability: float
    risk_band: Literal["Low", "Medium", "High", "Critical"]
    decision: Literal["APPROVE", "CHALLENGE", "BLOCK"]
    policy_reasons: list[str]
    shap_drivers: list[ShapDriver]
    engineered_features: dict[str, Any]
    threshold_used: float
    latency_ms: float
    created_at: datetime


class CaseReviewRequest(BaseModel):
    status: Literal["open", "confirmed_fraud", "false_positive", "escalated"]
    analyst_name: str = Field(default="Risk Analyst", min_length=1, max_length=80)
    notes: str = Field(default="", max_length=2000)


class AnalystReviewOut(BaseModel):
    status: str
    analyst_name: str
    notes: str
    reviewed_at: datetime | None = None


class CaseItem(BaseModel):
    id: int
    transaction_id: str
    merchant_name: str
    category: str
    amt: float
    trans_hour: int
    day_of_week: int
    geo_distance_km: float
    city: str
    state: str
    tx_count_1h: int
    tx_count_24h: int
    time_since_last_tx_min: float
    amt_to_card_avg_ratio: float
    fraud_probability: float
    risk_band: str
    decision: str
    policy_reasons: list[str]
    shap_drivers: list[ShapDriver]
    source: str
    created_at: datetime
    review: AnalystReviewOut


class CaseListResponse(BaseModel):
    total: int
    items: list[CaseItem]


class BatchRowResult(BaseModel):
    transaction_id: str
    merchant_name: str
    category: str
    amt: float
    fraud_probability: float
    risk_band: str
    decision: str
    top_driver: str


class BatchScoreResponse(BaseModel):
    filename: str
    total_rows: int
    blocked_count: int
    challenged_count: int
    approved_count: int
    avg_fraud_probability: float
    total_exposure_usd: float
    flagged_exposure_usd: float
    results: list[BatchRowResult]
    csv_download: str


class CategoryMetric(BaseModel):
    category: str
    total: int
    flagged: int
    avg_risk_pct: float
    total_amount: float


class DecisionCount(BaseModel):
    decision: str
    count: int


class RiskHistogramBucket(BaseModel):
    bucket: str
    count: int


class OverviewAnalyticsResponse(BaseModel):
    total_transactions: int
    blocked_count: int
    challenged_count: int
    approved_count: int
    open_cases: int
    confirmed_fraud_cases: int
    false_positive_cases: int
    total_volume_usd: float
    prevented_fraud_usd: float
    avg_latency_ms: float
    decision_breakdown: list[DecisionCount]
    category_metrics: list[CategoryMetric]
    risk_histogram: list[RiskHistogramBucket]
    recent_alerts: list[CaseItem]
