# FraudShield AI v2.0

**Production-Grade Transaction Fraud Detection, SHAP Explainability & Analyst Operations Platform**

FraudShield AI v2.0 is a full-stack machine learning risk console built with **Python**, **XGBoost + SHAP**, **FastAPI**, **SQLAlchemy**, and **React + TypeScript + Tailwind CSS**, trained on **1,048,575 real-world-structure transactions** from the Kaggle Sparkov Credit Card Transactions Fraud Detection benchmark (`kartik2112/fraud-detection`).

See [PRD.md](./PRD.md) for the complete Product Requirements Document.

---

## Architecture

```text
FraudSheild.AI/
├── PRD.md                        # Product Requirements Document
├── docker-compose.yml            # Multi-container orchestration (FastAPI + React/Nginx)
├── ml/
│   ├── download_data.py          # Downloads & chronologically splits Kaggle Sparkov dataset
│   ├── features.py               # Shared leakage-free geospatial + velocity feature pipeline
│   └── train.py                  # Benchmarks LogReg, Random Forest, XGBoost + exports artifacts
├── artifacts/
│   ├── fraud_model_latest.joblib # Winning XGBoost pipeline + category baselines
│   ├── model_metadata.json       # Hold-out metrics, threshold sweep, global importance
│   ├── sample_batch_transactions.csv
│   └── seed_transactions.json
├── backend/
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── app/
│   │   ├── main.py               # FastAPI app, lifespan seeding, CORS, timing middleware
│   │   ├── core/                 # Pydantic BaseSettings & structured logging
│   │   ├── db/                   # SQLAlchemy ORM (ScoredTransaction, AnalystReview, BatchJob)
│   │   ├── schemas/              # Strict Pydantic v2 contracts
│   │   ├── services/             # Inference + SHAP TreeExplainer + Policy Rule Engine
│   │   └── api/v1/               # /health, /score, /score/batch, /cases, /analytics, /model
│   └── tests/test_api.py         # Pytest suite
└── frontend/                     # React 18 + Vite + TypeScript + Tailwind + Recharts
    ├── Dockerfile
    └── src/
        ├── pages/                # Overview, Live Scoring, Case Queue, Batch CSV, Model Lab
        └── components/           # Layout, ScoreGauge, ShapChart, RiskBadges
```

---

## Model Benchmarks (Kaggle Sparkov Dataset)

Evaluated using **strict chronological splits** (786,431 train rows -> 262,144 unseen future hold-out test rows) and **causal behavioral velocity + Haversine geospatial features** (zero future leakage):

| Candidate Model | Validation PR-AUC | Validation ROC-AUC | Validation F1 |
| --- | --- | --- | --- |
| **XGBoost (Active)** | **0.9256** | **0.9985** | **0.8726** |
| Random Forest | 0.8835 | 0.9973 | 0.8085 |
| Logistic Regression | 0.2522 | 0.9627 | 0.4389 |

**Strict Out-of-Time Hold-Out Test Performance (262,144 transactions):**
- **ROC-AUC:** `0.9987`
- **PR-AUC:** `0.9165`
- **Precision:** `86.49%` (FPR: `0.069%` — only 179 false alerts out of 260,774 legitimate transactions)
- **Recall:** `83.65%`
- **F1 Score:** `0.8505`

---

## Quickstart (Local Development)

### 1. Download Dataset & Train Model (Optional — pre-trained artifacts included in `artifacts/`)
```powershell
python ml/download_data.py
python ml/train.py
```

### 2. Start the FastAPI Backend
```powershell
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```
- Interactive OpenAPI Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/v1/health`

### 3. Start the React + TypeScript Frontend
```powershell
cd frontend
npm install
npm run dev
```
- Risk Console UI: `http://localhost:5173`

### 4. Run Automated Tests
```powershell
pytest -v backend/tests/test_api.py
```

### 5. Run with Docker Compose
```powershell
docker compose up --build
```
- UI: `http://localhost:3000`
- API: `http://localhost:8000`
