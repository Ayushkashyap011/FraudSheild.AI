"""End-to-end API and inference test suite for FraudShield AI v2.0."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["database_ok"] is True


def test_score_high_risk_transaction(client: TestClient):
    payload = {
        "merchant_name": "fraud_Electronics_Hub",
        "category": "shopping_net",
        "amt": 1150.0,
        "trans_hour": 2,
        "day_of_week": 6,
        "geo_distance_km": 110.0,
        "city_pop": 250000,
        "cardholder_age": 34.0,
        "gender": "M",
        "tx_count_1h": 4,
        "tx_count_24h": 7,
        "time_since_last_tx_min": 4.0,
        "amt_to_card_avg_ratio": 9.5,
        "persist": True,
    }
    resp = client.post("/api/v1/score", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["decision"] in {"APPROVE", "CHALLENGE", "BLOCK"}
    assert len(data["shap_drivers"]) >= 3
    assert data["id"] is not None


def test_score_low_risk_transaction(client: TestClient):
    payload = {
        "merchant_name": "Fresh Mart Grocery",
        "category": "grocery_pos",
        "amt": 42.5,
        "trans_hour": 14,
        "day_of_week": 2,
        "geo_distance_km": 3.2,
        "city_pop": 120000,
        "cardholder_age": 41.0,
        "gender": "F",
        "tx_count_1h": 0,
        "tx_count_24h": 1,
        "time_since_last_tx_min": 600.0,
        "amt_to_card_avg_ratio": 0.9,
        "persist": False,
    }
    resp = client.post("/api/v1/score", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["fraud_probability"] < 0.30
    assert data["decision"] == "APPROVE"


def test_cases_and_review_workflow(client: TestClient):
    list_resp = client.get("/api/v1/cases?limit=10")
    assert list_resp.status_code == 200
    items = list_resp.json()["items"]
    assert len(items) > 0

    case_id = items[0]["id"]
    patch_resp = client.patch(
        f"/api/v1/cases/{case_id}/review",
        json={
            "status": "confirmed_fraud",
            "analyst_name": "QA Analyst",
            "notes": "Verified unauthorized midnight spend.",
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["review"]["status"] == "confirmed_fraud"
    assert updated["review"]["analyst_name"] == "QA Analyst"


def test_batch_csv_scoring(client: TestClient):
    csv_body = (
        "trans_num,merchant,category,amt,trans_hour,day_of_week,geo_distance_km,tx_count_1h\n"
        "T1001,Online Shop,shopping_net,980.0,2,6,95.0,4\n"
        "T1002,Neighborhood Coffee,food_dining,14.5,10,1,2.0,0\n"
    )
    files = {"file": ("test_batch.csv", io.BytesIO(csv_body.encode("utf-8")), "text/csv")}
    resp = client.post("/api/v1/score/batch", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_rows"] == 2
    assert len(body["results"]) == 2
    assert "decision" in body["csv_download"]


def test_analytics_and_model_info(client: TestClient):
    a_resp = client.get("/api/v1/analytics/overview")
    assert a_resp.status_code == 200
    assert a_resp.json()["total_transactions"] > 0

    m_resp = client.get("/api/v1/model/info")
    assert m_resp.status_code == 200
    assert "test_metrics" in m_resp.json()
    assert len(m_resp.json()["comparison_table"]) == 3
