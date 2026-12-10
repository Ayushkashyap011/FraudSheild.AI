"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.session import get_db
from backend.app.services.inference import inference_service

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    return {
        "status": "ok" if (inference_service.is_loaded and db_ok) else "degraded",
        "version": settings.app_version,
        "model_loaded": inference_service.is_loaded,
        "model_name": inference_service.artifact.get("model_name") if inference_service.artifact else None,
        "database_ok": db_ok,
    }
