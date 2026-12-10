"""Executive overview telemetry and analytics endpoints."""

from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from backend.app.db.models import ScoredTransaction
from backend.app.db.seed import serialize_case
from backend.app.db.session import get_db
from backend.app.schemas.fraud import (
    CategoryMetric,
    DecisionCount,
    OverviewAnalyticsResponse,
    RiskHistogramBucket,
)

router = APIRouter(tags=["analytics"])


@router.get("/analytics/overview", response_model=OverviewAnalyticsResponse)
def get_overview_analytics(db: Session = Depends(get_db)) -> OverviewAnalyticsResponse:
    rows = db.scalars(
        select(ScoredTransaction)
        .options(joinedload(ScoredTransaction.review))
        .order_by(desc(ScoredTransaction.created_at))
    ).all()

    total = len(rows)
    blocked = sum(1 for r in rows if r.decision == "BLOCK")
    challenged = sum(1 for r in rows if r.decision == "CHALLENGE")
    approved = sum(1 for r in rows if r.decision == "APPROVE")

    open_cases = sum(1 for r in rows if r.decision in {"BLOCK", "CHALLENGE"} and (r.review is None or r.review.status == "open"))
    confirmed_fraud = sum(1 for r in rows if r.review is not None and r.review.status == "confirmed_fraud")
    false_positives = sum(1 for r in rows if r.review is not None and r.review.status == "false_positive")

    total_vol = round(sum(r.amt for r in rows), 2)
    prevented_vol = round(sum(r.amt for r in rows if r.decision == "BLOCK"), 2)
    avg_latency = round(sum(r.latency_ms for r in rows) / total, 2) if total else 0.0

    cat_map: dict[str, dict] = defaultdict(lambda: {"total": 0, "flagged": 0, "risk_sum": 0.0, "amt_sum": 0.0})
    buckets = [0, 0, 0, 0, 0]  # 0-20, 20-40, 40-60, 60-80, 80-100

    for r in rows:
        c = cat_map[r.category]
        c["total"] += 1
        if r.decision in {"BLOCK", "CHALLENGE"}:
            c["flagged"] += 1
        c["risk_sum"] += r.fraud_probability * 100.0
        c["amt_sum"] += r.amt

        pct = min(max(r.fraud_probability * 100.0, 0.0), 99.99)
        buckets[int(pct // 20)] += 1

    cat_metrics = [
        CategoryMetric(
            category=cat,
            total=vals["total"],
            flagged=vals["flagged"],
            avg_risk_pct=round(vals["risk_sum"] / vals["total"], 1),
            total_amount=round(vals["amt_sum"], 2),
        )
        for cat, vals in cat_map.items()
    ]
    cat_metrics.sort(key=lambda m: (m.flagged, m.avg_risk_pct), reverse=True)

    bucket_labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    histogram = [
        RiskHistogramBucket(bucket=label, count=count)
        for label, count in zip(bucket_labels, buckets)
    ]

    recent_flagged = [r for r in rows if r.decision in {"BLOCK", "CHALLENGE"}][:8]
    if len(recent_flagged) < 6:
        recent_flagged = rows[:8]

    return OverviewAnalyticsResponse(
        total_transactions=total,
        blocked_count=blocked,
        challenged_count=challenged,
        approved_count=approved,
        open_cases=open_cases,
        confirmed_fraud_cases=confirmed_fraud,
        false_positive_cases=false_positives,
        total_volume_usd=total_vol,
        prevented_fraud_usd=prevented_vol,
        avg_latency_ms=avg_latency,
        decision_breakdown=[
            DecisionCount(decision="BLOCK", count=blocked),
            DecisionCount(decision="CHALLENGE", count=challenged),
            DecisionCount(decision="APPROVE", count=approved),
        ],
        category_metrics=cat_metrics[:10],
        risk_histogram=histogram,
        recent_alerts=[serialize_case(r) for r in recent_flagged],
    )
