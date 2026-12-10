"""Database seeding and shared ORM serialization helpers."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.db.models import AnalystReview, ScoredTransaction
from backend.app.schemas.fraud import AnalystReviewOut, CaseItem
from backend.app.services.inference import inference_service


def serialize_case(tx: ScoredTransaction) -> CaseItem:
    review = tx.review
    review_out = (
        AnalystReviewOut(
            status=review.status,
            analyst_name=review.analyst_name,
            notes=review.notes,
            reviewed_at=review.reviewed_at,
        )
        if review is not None
        else AnalystReviewOut(status="open", analyst_name="Unassigned", notes="", reviewed_at=None)
    )
    return CaseItem(
        id=tx.id,
        transaction_id=tx.transaction_id,
        merchant_name=tx.merchant_name,
        category=tx.category,
        amt=tx.amt,
        trans_hour=tx.trans_hour,
        day_of_week=tx.day_of_week,
        geo_distance_km=tx.geo_distance_km,
        city=tx.city,
        state=tx.state,
        tx_count_1h=tx.tx_count_1h,
        tx_count_24h=tx.tx_count_24h,
        time_since_last_tx_min=tx.time_since_last_tx_min,
        amt_to_card_avg_ratio=tx.amt_to_card_avg_ratio,
        fraud_probability=tx.fraud_probability,
        risk_band=tx.risk_band,
        decision=tx.decision,
        policy_reasons=tx.policy_reasons or [],
        shap_drivers=tx.shap_drivers or [],
        source=tx.source,
        created_at=tx.created_at,
        review=review_out,
    )


def persist_scored_transaction(
    db: Session,
    payload: dict,
    scored: dict,
    source: str = "live_api",
    created_at: datetime | None = None,
    initial_review_status: str = "open",
) -> ScoredTransaction:
    existing = db.scalar(
        select(ScoredTransaction).where(ScoredTransaction.transaction_id == scored["transaction_id"])
    )
    if existing is not None:
        return existing

    eng = scored["engineered_features"]
    tx = ScoredTransaction(
        transaction_id=scored["transaction_id"],
        merchant_name=scored["merchant_name"],
        category=scored["category"],
        amt=scored["amt"],
        trans_hour=int(eng.get("trans_hour", payload.get("trans_hour", 12))),
        day_of_week=int(eng.get("day_of_week", payload.get("day_of_week", 2))),
        geo_distance_km=float(eng.get("geo_distance_km", 0.0)),
        city=str(payload.get("city", "New York")),
        state=str(payload.get("state", "NY")),
        city_pop=int(payload.get("city_pop", 50000)),
        cardholder_age=float(eng.get("cardholder_age", 38.0)),
        gender=str(eng.get("gender", "M")),
        tx_count_1h=int(eng.get("tx_count_1h", 0)),
        tx_count_24h=int(eng.get("tx_count_24h", 1)),
        time_since_last_tx_min=float(eng.get("time_since_last_tx_min", 180.0)),
        amt_to_card_avg_ratio=float(eng.get("amt_to_card_avg_ratio", 1.0)),
        fraud_probability=scored["fraud_probability"],
        risk_band=scored["risk_band"],
        decision=scored["decision"],
        policy_reasons=scored["policy_reasons"],
        shap_drivers=scored["shap_drivers"],
        source=source,
        latency_ms=scored["latency_ms"],
        created_at=created_at or datetime.now(timezone.utc),
    )
    tx.review = AnalystReview(
        status=initial_review_status,
        analyst_name="System Auto-Triage" if initial_review_status != "open" else "Unassigned",
        notes="",
    )
    db.add(tx)
    db.commit()
    db.refresh(tx)
    return tx


def seed_initial_transactions(db: Session) -> None:
    count = db.scalar(select(func.count()).select_from(ScoredTransaction)) or 0
    if count > 0:
        return
    if not settings.seed_path.exists() or not inference_service.is_loaded:
        return

    records = json.loads(settings.seed_path.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    for idx, rec in enumerate(records):
        scored = inference_service.score_single(rec)
        # Keep realistic open cases for flagged transactions and auto-resolved for low risk
        if scored["decision"] == "APPROVE":
            init_status = "false_positive" if idx % 9 == 0 else "open"
        else:
            init_status = "open"
        ts = now - timedelta(minutes=(len(records) - idx) * 14)
        persist_scored_transaction(
            db,
            rec,
            scored,
            source="kaggle_holdout_stream",
            created_at=ts,
            initial_review_status=init_status,
        )
    logger.info("Seeded %d Kaggle hold-out transactions into SQLite store.", len(records))
