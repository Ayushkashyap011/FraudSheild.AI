"""SQLAlchemy ORM models for scored transactions, analyst triage, and batch jobs."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ScoredTransaction(Base):
    __tablename__ = "scored_transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    transaction_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    merchant_name: Mapped[str] = mapped_column(String(160), default="Unknown Merchant")
    category: Mapped[str] = mapped_column(String(64), index=True)
    amt: Mapped[float] = mapped_column(Float)
    trans_hour: Mapped[int] = mapped_column(Integer)
    day_of_week: Mapped[int] = mapped_column(Integer)
    geo_distance_km: Mapped[float] = mapped_column(Float)
    city: Mapped[str] = mapped_column(String(100), default="New York")
    state: Mapped[str] = mapped_column(String(32), default="NY")
    city_pop: Mapped[int] = mapped_column(Integer, default=50000)
    cardholder_age: Mapped[float] = mapped_column(Float, default=38.0)
    gender: Mapped[str] = mapped_column(String(8), default="M")
    tx_count_1h: Mapped[int] = mapped_column(Integer, default=0)
    tx_count_24h: Mapped[int] = mapped_column(Integer, default=1)
    time_since_last_tx_min: Mapped[float] = mapped_column(Float, default=180.0)
    amt_to_card_avg_ratio: Mapped[float] = mapped_column(Float, default=1.0)

    fraud_probability: Mapped[float] = mapped_column(Float, index=True)
    risk_band: Mapped[str] = mapped_column(String(24), index=True)  # Low / Medium / High / Critical
    decision: Mapped[str] = mapped_column(String(24), index=True)  # APPROVE / CHALLENGE / BLOCK
    policy_reasons: Mapped[list[str]] = mapped_column(JSON, default=list)
    shap_drivers: Mapped[list[dict]] = mapped_column(JSON, default=list)
    source: Mapped[str] = mapped_column(String(32), default="live_api")  # live_api / batch / seed
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)

    review: Mapped["AnalystReview | None"] = relationship(
        back_populates="transaction",
        uselist=False,
        cascade="all, delete-orphan",
    )


class AnalystReview(Base):
    __tablename__ = "analyst_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    transaction_db_id: Mapped[int] = mapped_column(
        ForeignKey("scored_transactions.id", ondelete="CASCADE"), unique=True, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), default="open", index=True
    )  # open / confirmed_fraud / false_positive / escalated
    analyst_name: Mapped[str] = mapped_column(String(80), default="Risk Analyst")
    notes: Mapped[str] = mapped_column(Text, default="")
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    transaction: Mapped[ScoredTransaction] = relationship(back_populates="review")


class BatchJob(Base):
    __tablename__ = "batch_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    total_rows: Mapped[int] = mapped_column(Integer)
    blocked_count: Mapped[int] = mapped_column(Integer)
    challenged_count: Mapped[int] = mapped_column(Integer)
    approved_count: Mapped[int] = mapped_column(Integer)
    avg_fraud_probability: Mapped[float] = mapped_column(Float)
    total_exposure_usd: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
