"""Model metadata, benchmark comparison, and threshold sweep endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.services.inference import inference_service

router = APIRouter(tags=["model"])


@router.get("/model/info")
def get_model_info() -> dict:
    if not inference_service.is_loaded or not inference_service.metadata:
        raise HTTPException(status_code=503, detail="Model metadata is not available.")
    return inference_service.metadata
