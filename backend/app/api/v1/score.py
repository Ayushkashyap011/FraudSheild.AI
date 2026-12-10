"""Real-time single transaction and batch CSV scoring endpoints."""

from __future__ import annotations

import io
from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import BatchJob
from backend.app.db.seed import persist_scored_transaction
from backend.app.db.session import get_db
from backend.app.schemas.fraud import (
    BatchRowResult,
    BatchScoreResponse,
    TransactionScoreRequest,
    TransactionScoreResponse,
)
from backend.app.services.inference import inference_service

router = APIRouter(tags=["scoring"])


@router.post("/score", response_model=TransactionScoreResponse)
def score_transaction(
    payload: TransactionScoreRequest,
    db: Session = Depends(get_db),
) -> TransactionScoreResponse:
    if not inference_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML model artifact is not loaded.")

    raw_dict = payload.model_dump()
    scored = inference_service.score_single(raw_dict)

    record_id = None
    created_at = datetime.now(timezone.utc)
    if payload.persist:
        tx = persist_scored_transaction(db, raw_dict, scored, source="live_api", created_at=created_at)
        record_id = tx.id
        created_at = tx.created_at

    return TransactionScoreResponse(
        id=record_id,
        created_at=created_at,
        **scored,
    )


@router.post("/score/batch", response_model=BatchScoreResponse)
async def score_batch_csv(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> BatchScoreResponse:
    if not inference_service.is_loaded:
        raise HTTPException(status_code=503, detail="ML model artifact is not loaded.")

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 rows.")
    if len(df) > settings.max_batch_rows:
        raise HTTPException(
            status_code=400,
            detail=f"CSV exceeds maximum supported batch size ({settings.max_batch_rows:,} rows).",
        )

    try:
        scored_df = inference_service.score_batch_dataframe(df)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    blocked = int((scored_df["decision"] == "BLOCK").sum())
    challenged = int((scored_df["decision"] == "CHALLENGE").sum())
    approved = int((scored_df["decision"] == "APPROVE").sum())
    avg_prob = round(float(scored_df["fraud_probability"].mean()), 5)
    total_exp = round(float(scored_df["amt"].sum()), 2)
    flagged_exp = round(
        float(scored_df.loc[scored_df["decision"].isin(["BLOCK", "CHALLENGE"]), "amt"].sum()),
        2,
    )

    job = BatchJob(
        filename=file.filename,
        total_rows=len(scored_df),
        blocked_count=blocked,
        challenged_count=challenged,
        approved_count=approved,
        avg_fraud_probability=avg_prob,
        total_exposure_usd=total_exp,
    )
    db.add(job)
    db.commit()

    preview_df = scored_df.sort_values("fraud_probability", ascending=False).head(200)
    results = [
        BatchRowResult(
            transaction_id=str(row["transaction_id"]),
            merchant_name=str(row["merchant_name"]),
            category=str(row["category"]),
            amt=round(float(row["amt"]), 2),
            fraud_probability=round(float(row["fraud_probability"]), 5),
            risk_band=str(row["risk_band"]),
            decision=str(row["decision"]),
            top_driver=str(row["top_driver"]),
        )
        for _, row in preview_df.iterrows()
    ]

    export_cols = [
        "transaction_id",
        "merchant_name",
        "category",
        "amt",
        "fraud_probability",
        "risk_band",
        "decision",
        "top_driver",
    ]
    csv_download = scored_df[export_cols].to_csv(index=False)

    return BatchScoreResponse(
        filename=file.filename,
        total_rows=len(scored_df),
        blocked_count=blocked,
        challenged_count=challenged,
        approved_count=approved,
        avg_fraud_probability=avg_prob,
        total_exposure_usd=total_exp,
        flagged_exposure_usd=flagged_exp,
        results=results,
        csv_download=csv_download,
    )


@router.get("/score/batch/sample")
def download_sample_batch_csv() -> FileResponse:
    if not settings.sample_batch_path.exists():
        raise HTTPException(status_code=404, detail="Sample batch CSV not generated yet.")
    return FileResponse(
        path=settings.sample_batch_path,
        filename="fraudshield_sample_batch.csv",
        media_type="text/csv",
    )
