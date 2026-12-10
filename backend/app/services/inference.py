"""Model artifact loader, fast inference, and aggregated SHAP explainability."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.services.rule_engine import evaluate_policy
from ml.features import (
    FEATURE_DISPLAY_NAMES,
    MODEL_FEATURES,
    build_single_feature_row,
    haversine_km,
)


class FraudInferenceService:
    """Thread-safe in-memory model & SHAP explainer container."""

    def __init__(self) -> None:
        self.artifact: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self.explainer: Any = None
        self.transformed_feature_names: list[str] = []

    @property
    def is_loaded(self) -> bool:
        return self.artifact is not None

    def load(
        self,
        model_path: Path | None = None,
        metadata_path: Path | None = None,
    ) -> None:
        m_path = model_path or settings.model_path
        meta_path = metadata_path or settings.metadata_path

        if not m_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {m_path}. Run `python ml/train.py` first."
            )

        self.artifact = joblib.load(m_path)
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        pipeline = self.artifact["pipeline"]
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]
        self.transformed_feature_names = list(preprocessor.get_feature_names_out())

        background_df = self.artifact.get("background_data")
        if isinstance(background_df, pd.DataFrame) and not background_df.empty:
            bg_transformed = preprocessor.transform(background_df[MODEL_FEATURES])
        else:
            bg_transformed = None

        model_cls_name = type(model).__name__
        try:
            if "XGB" in model_cls_name or "Forest" in model_cls_name:
                self.explainer = shap.TreeExplainer(model)
            elif bg_transformed is not None:
                self.explainer = shap.LinearExplainer(model, bg_transformed)
            else:
                self.explainer = None
        except Exception as exc:
            logger.warning("SHAP specialized explainer fallback triggered: %s", exc)
            self.explainer = None

        logger.info(
            "Loaded model '%s' (threshold=%.4f) from %s",
            self.artifact.get("model_name"),
            self.artifact.get("threshold", 0.5),
            m_path,
        )

    def _compute_shap_drivers(
        self,
        feature_df: pd.DataFrame,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        assert self.artifact is not None
        pipeline = self.artifact["pipeline"]
        preprocessor = pipeline.named_steps["preprocessor"]
        row_values = feature_df.iloc[0].to_dict()

        if self.explainer is not None:
            transformed = preprocessor.transform(feature_df[MODEL_FEATURES])
            shap_out = self.explainer.shap_values(transformed)
            # Handle binary classifier list / 3D outputs from RandomForest vs XGBoost
            if isinstance(shap_out, list):
                vec = np.asarray(shap_out[1] if len(shap_out) > 1 else shap_out[0]).reshape(-1)
            else:
                arr = np.asarray(shap_out)
                if arr.ndim == 3:
                    vec = arr[0, :, 1]
                else:
                    vec = arr.reshape(-1)

            # Aggregate one-hot encoded categoricals back to base features
            agg_shap: dict[str, float] = {}
            for raw_name, val in zip(self.transformed_feature_names, vec):
                clean = raw_name.split("__", 1)[-1]
                if clean.startswith("category_"):
                    base = "category"
                elif clean.startswith("gender_"):
                    base = "gender"
                else:
                    base = clean
                agg_shap[base] = agg_shap.get(base, 0.0) + float(val)
        else:
            # Deterministic importance fallback if explainer unavailable
            agg_shap = {
                item["feature"]: float(item["importance"])
                for item in self.artifact.get("global_feature_importance", [])
            }

        drivers = []
        for feat, s_val in agg_shap.items():
            raw_val = row_values.get(feat, "")
            if isinstance(raw_val, (float, np.floating)):
                display_val: Any = round(float(raw_val), 2)
            elif isinstance(raw_val, (int, np.integer)):
                display_val = int(raw_val)
            else:
                display_val = str(raw_val)

            drivers.append(
                {
                    "feature": feat,
                    "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                    "value": display_val,
                    "shap_value": round(float(s_val), 4),
                    "impact": "increases_risk" if s_val >= 0 else "decreases_risk",
                }
            )

        drivers.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        return drivers[:top_k]

    def score_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.is_loaded or self.artifact is None:
            raise RuntimeError("Model artifact is not loaded.")

        t0 = time.perf_counter()
        category_baselines = self.artifact.get("category_baselines", {})
        feature_df = build_single_feature_row(payload, category_baselines)
        prob = float(self.artifact["pipeline"].predict_proba(feature_df)[:, 1][0])

        engineered = feature_df.iloc[0].to_dict()
        review_thr = float(self.artifact.get("review_threshold", settings.review_threshold))
        block_thr = float(self.artifact.get("block_threshold", settings.block_threshold))
        policy = evaluate_policy(prob, engineered, review_threshold=review_thr, block_threshold=block_thr)
        shap_drivers = self._compute_shap_drivers(feature_df, top_k=6)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        tx_id = payload.get("transaction_id") or f"TXN-{uuid.uuid4().hex[:10].upper()}"
        return {
            "transaction_id": tx_id,
            "merchant_name": payload.get("merchant_name", "Online Retail Merchant"),
            "category": engineered["category"],
            "amt": round(float(engineered["amt"]), 2),
            "fraud_probability": round(prob, 5),
            "risk_band": policy.risk_band,
            "decision": policy.decision,
            "policy_reasons": policy.reasons,
            "shap_drivers": shap_drivers,
            "engineered_features": {
                k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
                for k, v in engineered.items()
            },
            "threshold_used": block_thr,
            "latency_ms": latency_ms,
        }

    def score_batch_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_loaded or self.artifact is None:
            raise RuntimeError("Model artifact is not loaded.")

        work = df.copy()
        if "amt" not in work.columns or "category" not in work.columns:
            raise ValueError("Uploaded CSV must contain at least `amt` and `category` columns.")

        category_baselines = self.artifact.get("category_baselines", {})
        global_mean = float(category_baselines.get("__global__", 70.0))

        def _col_num(col: str, default: float) -> pd.Series:
            if col in work.columns:
                return pd.to_numeric(work[col], errors="coerce").fillna(default)
            return pd.Series(default, index=work.index, dtype=float)

        work["amt"] = _col_num("amt", 1.0).clip(lower=0.01)
        work["amt_log"] = np.log1p(work["amt"])
        work["trans_hour"] = _col_num("trans_hour", 12).astype(int).clip(0, 23)
        work["day_of_week"] = _col_num("day_of_week", 2).astype(int).clip(0, 6)
        work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
        work["is_night"] = ((work["trans_hour"] >= 0) & (work["trans_hour"] <= 5)).astype(int)

        if "geo_distance_km" in work.columns:
            work["geo_distance_km"] = _col_num("geo_distance_km", 15.0).clip(lower=0.0)
        elif {"lat", "long", "merch_lat", "merch_long"}.issubset(work.columns):
            work["geo_distance_km"] = haversine_km(
                _col_num("lat", 40.7).to_numpy(),
                _col_num("long", -74.0).to_numpy(),
                _col_num("merch_lat", 40.7).to_numpy(),
                _col_num("merch_long", -74.0).to_numpy(),
            )
        else:
            work["geo_distance_km"] = 15.0

        work["city_pop"] = _col_num("city_pop", 50000).clip(lower=0)
        work["city_pop_log"] = np.log1p(work["city_pop"])
        work["cardholder_age"] = _col_num("cardholder_age", 38.0).clip(18, 100)
        work["tx_count_1h"] = _col_num("tx_count_1h", 0).astype(int).clip(lower=0)
        work["tx_count_24h"] = _col_num("tx_count_24h", 1).astype(int).clip(lower=0)
        work["time_since_last_tx_min"] = _col_num("time_since_last_tx_min", 180.0).clip(lower=0.0)
        work["category"] = work["category"].astype(str)
        work["gender"] = (
            work["gender"].fillna("M").astype(str)
            if "gender" in work.columns
            else pd.Series("M", index=work.index, dtype=str)
        )

        cat_means = work["category"].map(category_baselines).fillna(global_mean).clip(lower=1.0)
        work["amt_to_cat_avg_ratio"] = (work["amt"] / cat_means).round(4)

        if "amt_to_card_avg_ratio" in work.columns:
            work["amt_to_card_avg_ratio"] = pd.to_numeric(
                work["amt_to_card_avg_ratio"], errors="coerce"
            ).fillna(work["amt_to_cat_avg_ratio"]).clip(0.0, 200.0)
        else:
            work["amt_to_card_avg_ratio"] = work["amt_to_cat_avg_ratio"].clip(0.0, 200.0)

        probs = self.artifact["pipeline"].predict_proba(work[MODEL_FEATURES])[:, 1]
        review_thr = float(self.artifact.get("review_threshold", settings.review_threshold))
        block_thr = float(self.artifact.get("block_threshold", settings.block_threshold))

        work["fraud_probability"] = np.round(probs, 5)
        decisions = []
        risk_bands = []
        top_drivers = []
        for idx, prob in enumerate(probs):
            row_dict = work.iloc[idx].to_dict()
            pol = evaluate_policy(float(prob), row_dict, review_threshold=review_thr, block_threshold=block_thr)
            decisions.append(pol.decision)
            risk_bands.append(pol.risk_band)
            top_drivers.append(pol.reasons[0] if pol.reasons else "Low risk baseline")

        work["decision"] = decisions
        work["risk_band"] = risk_bands
        work["top_driver"] = top_drivers

        if "trans_num" in work.columns and "transaction_id" not in work.columns:
            work["transaction_id"] = work["trans_num"].astype(str)
        elif "transaction_id" not in work.columns:
            work["transaction_id"] = [f"BATCH-{i+1:05d}" for i in range(len(work))]

        if "merchant" in work.columns and "merchant_name" not in work.columns:
            work["merchant_name"] = work["merchant"].astype(str).str.replace("fraud_", "", regex=False)
        elif "merchant_name" not in work.columns:
            work["merchant_name"] = "Merchant"

        return work


inference_service = FraudInferenceService()
