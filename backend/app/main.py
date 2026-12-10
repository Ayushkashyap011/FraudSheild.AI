"""FraudShield AI v2.0 FastAPI application entrypoint."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1 import analytics, cases, health, model, score
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.db.seed import seed_initial_transactions
from backend.app.db.session import Base, SessionLocal, engine
from backend.app.services.inference import inference_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    if settings.model_path.exists():
        inference_service.load()
        with SessionLocal() as db:
            seed_initial_transactions(db)
    else:
        logger.warning("Model artifact missing at %s; run ml/train.py.", settings.model_path)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Production transaction fraud scoring, SHAP explainability, and analyst triage API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


app.include_router(health.router, prefix=settings.api_v1_prefix)
app.include_router(score.router, prefix=settings.api_v1_prefix)
app.include_router(cases.router, prefix=settings.api_v1_prefix)
app.include_router(analytics.router, prefix=settings.api_v1_prefix)
app.include_router(model.router, prefix=settings.api_v1_prefix)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
    }
