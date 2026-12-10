"""Analyst case triage queue and disposition feedback endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, or_, select
from sqlalchemy.orm import Session, joinedload

from backend.app.db.models import AnalystReview, ScoredTransaction
from backend.app.db.seed import serialize_case
from backend.app.db.session import get_db
from backend.app.schemas.fraud import CaseItem, CaseListResponse, CaseReviewRequest

router = APIRouter(tags=["cases"])


@router.get("/cases", response_model=CaseListResponse)
def list_cases(
    decision: str | None = Query(default=None),
    status: str | None = Query(default=None),
    category: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> CaseListResponse:
    stmt = (
        select(ScoredTransaction)
        .options(joinedload(ScoredTransaction.review))
        .outerjoin(AnalystReview)
    )

    if decision and decision != "ALL":
        stmt = stmt.where(ScoredTransaction.decision == decision)
    if category and category != "ALL":
        stmt = stmt.where(ScoredTransaction.category == category)
    if status and status != "ALL":
        stmt = stmt.where(AnalystReview.status == status)
    if search:
        pattern = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                ScoredTransaction.transaction_id.ilike(pattern),
                ScoredTransaction.merchant_name.ilike(pattern),
                ScoredTransaction.city.ilike(pattern),
            )
        )

    all_rows = db.scalars(stmt.order_by(desc(ScoredTransaction.created_at))).all()
    total = len(all_rows)
    sliced = all_rows[offset : offset + limit]

    return CaseListResponse(
        total=total,
        items=[serialize_case(tx) for tx in sliced],
    )


@router.patch("/cases/{case_id}/review", response_model=CaseItem)
def review_case(
    case_id: int,
    payload: CaseReviewRequest,
    db: Session = Depends(get_db),
) -> CaseItem:
    tx = db.scalar(
        select(ScoredTransaction)
        .options(joinedload(ScoredTransaction.review))
        .where(ScoredTransaction.id == case_id)
    )
    if tx is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")

    if tx.review is None:
        tx.review = AnalystReview(
            transaction_db_id=tx.id,
            status=payload.status,
            analyst_name=payload.analyst_name,
            notes=payload.notes,
            reviewed_at=datetime.now(timezone.utc),
        )
    else:
        tx.review.status = payload.status
        tx.review.analyst_name = payload.analyst_name
        tx.review.notes = payload.notes
        tx.review.reviewed_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(tx)
    return serialize_case(tx)
