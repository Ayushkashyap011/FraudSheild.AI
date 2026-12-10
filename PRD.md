# Product Requirements Document (PRD): FraudShield AI v2.0

**Document Status:** Production Reconstruction Spec  
**Product Name:** FraudShield AI  
**Repository:** `Ayushkashyap011/FraudSheild.AI`  
**Stack:** Python 3.11+, FastAPI, SQLAlchemy (SQLite/PostgreSQL-ready), XGBoost / Scikit-Learn / SHAP, React 18, TypeScript, Vite, Tailwind CSS  

---

## 1. Executive Summary & Problem Statement

### 1.1 Background
FraudShield AI v1 was a portfolio prototype built on a 50,000-row synthetic dataset with a monolithic Streamlit script. While it demonstrated basic scoring concepts, it suffered from critical gaps that prevented real-world readiness:
- **Unrealistic synthetic data:** Hand-crafted sigmoid rules yielded weak separation (hold-out F1 of 0.19, precision of 14%) and caused tree models to underperform Logistic Regression.
- **No separation of concerns:** Training, inference, UI rendering, and static HTML/CSS were tightly coupled in a single Python process.
- **Broken & incomplete analyst workflow:** Risk drivers were mismatched between `predict.py` and `app.py`, batch scoring was absent from the UI, and analyst decisions were never persisted to a database.
- **No REST API or schema contracts:** Predictions could not be consumed by external payment gateways, checkout services, or automated pipelines.

### 1.2 Product Vision
**FraudShield AI v2.0** is a production-grade, explainable **Real-Time Transaction Risk & Fraud Operations Platform** designed for fintech risk teams, payment processors, and fraud analysts. It combines:
1. **Real-world benchmark training data** from Kaggle's Sparkov Credit Card Transactions Fraud Detection Dataset (`kartik2112/fraud-detection`, ~1.85M labeled transactions across `fraudTrain.csv` and `fraudTest.csv`).
2. **Leakage-free causal feature engineering** (geospatial Haversine distance, cardholder behavioral velocity, temporal risk windows, and amount-vs-baseline ratios).
3. **High-performance FastAPI inference & case-management backend** with strict Pydantic v2 contracts, a hybrid ML + Policy Decision Engine (`APPROVE` / `CHALLENGE` / `REVIEW` / `BLOCK`), SHAP per-transaction explainability, and SQLite/SQLAlchemy persistence.
4. **Enterprise React + TypeScript Risk Console** built for clarity, speed, and zero visual clutter: Executive Overview, Live Transaction Simulator, Analyst Triage Queue, Batch CSV Scorer, and Model Performance Lab.

---

## 2. Target Users & Core Personas

| Persona | Primary Goals | Key Workflows |
| --- | --- | --- |
| **Fraud Operations Analyst** | Rapidly triage flagged alerts, understand *why* a transaction scored high, and record final disposition (`Confirmed Fraud` vs `False Positive`). | Case Triage Queue, SHAP Driver Inspection, Audit Notes |
| **Risk & Policy Manager** | Monitor overall fraud capture rate, false-positive friction, category exposure, and decision thresholds. | Overview Telemetry, Threshold What-If Simulator, Policy Tiers |
| **ML / Platform Engineer** | Benchmark candidate models, verify zero-leakage chronological evaluation, integrate scoring API into payment flows. | REST `/api/v1/score` & `/batch`, Model Lab Metrics, Swagger OpenAPI |

---

## 3. Dataset & Machine Learning Architecture

### 3.1 Dataset Selection (Kaggle Benchmark)
- **Source:** Kaggle *Credit Card Transactions Fraud Detection Dataset* (`kartik2112/fraud-detection`, generated via Sparkov).
- **Scale & Split:**
  - `fraudTrain.csv` (~1,296,675 transactions; Jan 2019 – Jun 2020) -> Chronological train & validation split.
  - `fraudTest.csv` (~555,719 transactions; Jun 2020 – Dec 2020) -> Strict out-of-time hold-out test split.
- **Why this dataset:** Unlike anonymized PCA datasets (`V1..V28`), Sparkov provides human-interpretable merchant categories (`shopping_net`, `grocery_pos`, `misc_net`, etc.), exact transaction amounts, cardholder coordinates vs. merchant coordinates, timestamps, demographics, and real cardholder sequences (~0.52%–0.58% realistic fraud prevalence).

### 3.2 Leakage-Free Feature Engineering (`ml/features.py` & `backend/app/services/feature_eng.py`)
All features are computed strictly causally (using only past observations or training-split statistics) and shared identically between training and live API inference:
- **Monetary & Relative Value:** `amt`, `amt_log`, `amt_to_cat_avg_ratio`, `amt_to_card_avg_ratio`
- **Geospatial Risk:** `geo_distance_km` (Haversine distance between cardholder `(lat, long)` and merchant `(merch_lat, merch_long)`), `city_pop_log`
- **Temporal Patterns:** `trans_hour`, `day_of_week`, `is_weekend`, `is_night` (00:00–05:59)
- **Cardholder Behavioral Velocity:** `tx_count_1h`, `tx_count_24h`, `time_since_last_tx_min`
- **Context & Demographics:** `category`, `gender`, `cardholder_age`

### 3.3 Modeling, Imbalance Handling & Calibration
- **Candidate Models Compared:**
  1. `Logistic Regression` (scaled + class-weighted baseline)
  2. `Random Forest` (class-weighted ensemble)
  3. `XGBoost` (`scale_pos_weight` tuned for extreme class imbalance — avoids synthetic SMOTE distortion on ~1.85M real transactions while preserving calibrated probability ranking)
- **Model Selection Criterion:** Validation **PR-AUC (Average Precision)** + **F1 at tuned operating threshold**, evaluated on the strict out-of-time `fraudTest.csv` hold-out set.
- **Explainability:** Exact `shap.TreeExplainer` (for tree models) / `shap.LinearExplainer` returning top positive and negative risk drivers in human-readable business terms per transaction.

---

## 4. Decision Policy Engine

Raw ML probabilities are translated into deterministic operational actions:
- **APPROVE** (`prob < review_threshold`, e.g., `< 0.30`): Low risk, frictionless approval.
- **CHALLENGE / 3DS** (`0.30 <= prob < block_threshold`, e.g., `0.30–0.70`): Step-up verification (OTP / 3-D Secure) + optional analyst review.
- **BLOCK & ALERT** (`prob >= block_threshold`, e.g., `>= 0.70`): High-confidence fraud; transaction blocked and auto-routed to the Analyst Case Queue.

---

## 5. System Architecture & Functional Requirements

### 5.1 Backend Service (`FastAPI`)
| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/v1/health` | `GET` | Service liveness, loaded model version, DB status |
| `/api/v1/score` | `POST` | Real-time single transaction scoring, SHAP drivers, policy decision, optional persistence to Alert Queue |
| `/api/v1/score/batch` | `POST` | Multipart CSV upload scoring up to 10,000 rows with summary stats and downloadable results |
| `/api/v1/cases` | `GET` | Paginated, filterable alert queue (by decision, status, category, search query) |
| `/api/v1/cases/{id}/review` | `PATCH` | Analyst disposition (`confirmed_fraud`, `false_positive`, `escalated`) + notes persisted to DB |
| `/api/v1/analytics/overview` | `GET` | Aggregated telemetry: total scored, block rate, fraud rate by category, risk score histogram, recent alerts |
| `/api/v1/model/info` | `GET` | Model comparison benchmarks, hold-out ROC-AUC / PR-AUC / F1 / confusion matrix, global feature importance, threshold sweep curve |

### 5.2 Persistence Layer (`SQLAlchemy`)
- `scored_transactions`: Stores transaction metadata, engineered risk signals, probability score, policy decision, top SHAP drivers (JSON), and source (`live_api` / `batch` / `seed`).
- `analyst_reviews`: Linked 1:1/1:N to `scored_transactions` storing `status` (`open`, `confirmed_fraud`, `false_positive`, `escalated`), `analyst_name`, `notes`, and `reviewed_at`.
- `batch_jobs`: Tracks uploaded CSV filename, row count, flagged count, avg risk score, and timestamp.

### 5.3 Frontend Application (`React + TypeScript + Tailwind`)
Design language: **Modern Fintech Risk Console** (clean slate-50 light workspace with crisp white cards, subtle 1px borders, high-contrast typography, tabular numbers, and semantic status pills — zero cluttered gradients).
1. **Overview Dashboard:** 4 KPI cards, Fraud Rate by Category chart, Risk Score Distribution, Policy Action breakdown, and Live Flagged Feed.
2. **Live Transaction Simulator:** Clean structured form + one-click realistic presets (*High-Risk Midnight Online Gift/Shopping*, *Cross-State Card-Present Spike*, *Routine Local Grocery*) -> instant risk gauge, policy verdict badge, and interactive SHAP horizontal waterfall chart.
3. **Case Triage Queue:** Filterable investigation table; clicking any alert opens a slide-over/detail inspector showing transaction context, geo-distance, velocity, SHAP drivers, and analyst resolution controls.
4. **Batch CSV Scoring:** Drag-and-drop CSV uploader (with sample CSV download), instant batch scoring summary metrics, flagged table preview, and CSV export.
5. **Model Lab:** Model comparison matrix (LogReg vs Random Forest vs XGBoost), confusion matrix, interactive threshold trade-off explorer (Precision vs Recall vs F1), and global SHAP/feature importance.

---

## 6. Non-Functional Requirements

- **Latency:** Single-transaction `/api/v1/score` + SHAP explanation `< 50 ms` p95.
- **Reliability:** Graceful validation errors (`422`), structured logging with request IDs, and deterministic startup seeding of realistic hold-out transactions so the dashboard is immediately actionable on first boot.
- **Testing & CI Readiness:** Automated `pytest` coverage across inference, feature engineering, API routes, and DB persistence; TypeScript strict compilation (`tsc --noEmit`) + Vite production build verification.
- **Containerization:** Ready-to-run `Dockerfile`s for backend and frontend orchestrated via `docker-compose.yml`.

---

## 7. Migration & Reconstruction Scope

Legacy Streamlit files (`app/app.py`, `src/generate_data.py`, `src/train.py`, `src/predict.py`, `config.py`) will be replaced cleanly by the modular `ml/`, `backend/`, and `frontend/` architecture in this repository, preserving git history while delivering a cohesive, production-grade product.
