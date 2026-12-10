"""Application settings for FraudShield AI FastAPI backend."""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUDSHIELD_", extra="ignore")

    app_name: str = "FraudShield AI"
    app_version: str = "2.0.0"
    api_v1_prefix: str = "/api/v1"
    debug: bool = False

    database_url: str = f"sqlite:///{(ROOT_DIR / 'fraudshield.db').as_posix()}"
    model_path: Path = ROOT_DIR / "artifacts" / "fraud_model_latest.joblib"
    metadata_path: Path = ROOT_DIR / "artifacts" / "model_metadata.json"
    seed_path: Path = ROOT_DIR / "artifacts" / "seed_transactions.json"
    sample_batch_path: Path = ROOT_DIR / "artifacts" / "sample_batch_transactions.csv"

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8080",
    ]

    review_threshold: float = 0.30
    block_threshold: float = 0.70
    max_batch_rows: int = 10000


settings = Settings()
