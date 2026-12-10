 # FraudShield AI v2.0 — Complete Project Guide

---

## 1. What Is This Project?

**FraudShield AI** is a full-stack, real-time **Credit Card & Financial Transaction Fraud Detection and Risk Operations Platform**.

It takes raw incoming payment transactions (merchant, category, amount, timestamp, cardholder location, merchant location, and cardholder velocity), predicts the probability of fraud in milliseconds using an **XGBoost** machine learning model trained on over **1.04 million real-world-structure transactions**, explains *why* each transaction is risky using **SHAP (SHapley Additive exPlanations)**, applies deterministic **risk policy rules** (`APPROVE`, `CHALLENGE`, or `BLOCK`), and gives fraud analysts a dedicated **React + TypeScript operations console** to investigate, triage, batch-score, and audit transactions.

---

## 2. Purpose of This Project

The core purpose of FraudShield AI is to bridge the gap between a raw ML notebook/model and an actual **usable fintech risk product**:

1. **Protect revenue & cardholders in real time:** Catch fraudulent transactions before settlement without adding friction to legitimate customers.
2. **Make AI decisions transparent & auditable:** Payment teams and regulators cannot act on black-box scores. FraudShield AI surfaces exact per-transaction SHAP risk drivers (e.g., *late-night window*, *merchant category*, *amount spike vs. cardholder average*) alongside policy reasons.
3. **Streamline fraud analyst operations:** Instead of manually inspecting spreadsheets, analysts get a prioritized alert queue, one-click disposition tracking (`Confirmed Fraud`, `False Positive`, `Escalated`), investigation notes, and batch CSV scoring.
4. **Provide a production API contract:** Any checkout service, payment gateway, or internal tool can call `POST /api/v1/score` over REST JSON and receive a sub-second decision.

---

## 3. Why Is It Needed?

### 3.1 The Real-World Industry Problem
- **Extreme Class Imbalance:** In real card networks, fraud accounts for roughly **0.5%** of all transactions (in our Kaggle Sparkov dataset, `0.589%` in train and `0.523%` in test). Naive accuracy is useless—a model that predicts "Not Fraud" for every transaction is 99.4% accurate while missing 100% of fraud.
- **Cost of False Positives:** Blocking a legitimate customer's card ("false positive") damages customer trust and loses merchant revenue. A production system must balance **Recall** (catching fraud) with high **Precision** (keeping false-alert rates tiny).
- **Data Leakage Traps:** Evaluating fraud models with random train/test splits leaks future card behavior into the past and inflates metrics artificially. Production fraud models must be trained and evaluated **chronologically** using strictly causal features.
- **Black-Box Friction:** When a transaction is blocked or challenged, support teams and analysts need to know *which signals* drove the score.

### 3.2 Why Version 1 Was Rebuilt
The original v1 prototype used a 50,000-row synthetic script (`generate_data.py`), a single-file Streamlit UI (`app/app.py`), no REST API, no database persistence, and weak hold-out separation (`Precision: 14.06%`, `Recall: 31.47%`, `F1: 0.1944`).

Reconstructing it into **v2.0** transformed it into a clean, decoupled product with:
- A real 1M+ transaction Kaggle benchmark dataset.
- Chronological train/validation/test separation with zero leakage.
- A **FastAPI + SQLAlchemy** backend with strict Pydantic v2 validation and persistent case storage.
- A clean **React + TypeScript + Tailwind CSS** Risk Operations Console.

---

## 4. What We Used (Tech Stack & Dataset)

### 4.1 Dataset: Kaggle Sparkov Credit Card Transactions (`kartik2112/fraud-detection`)
- **Total Size:** **1,048,575 transactions** (`786,431` chronological training rows + `262,144` unseen future hold-out test rows).
- **Why Sparkov instead of anonymized PCA datasets (`V1..V28`):** Sparkov retains human-readable business fields—transaction amount (`amt`), 14 merchant categories (`shopping_net`, `grocery_pos`, `gas_transport`, `misc_net`, `travel`, etc.), merchant names, timestamps, cardholder coordinates (`lat`, `long`), merchant coordinates (`merch_lat`, `merch_long`), city population, gender, and date of birth.

### 4.2 Technology Stack

| Layer | Technology | Why It Was Chosen |
| --- | --- | --- |
| **ML & Data** | Python 3.11, Pandas, NumPy, Scikit-Learn | Vectorized data prep, preprocessing pipelines (`StandardScaler`, `OneHotEncoder`), chronological evaluation |
| **Gradient Boosting** | XGBoost (`tree_method="hist"`, `scale_pos_weight`) | Handles extreme `0.5%` fraud imbalance accurately and scores in milliseconds without SMOTE distortion |
| **Explainability** | SHAP (`shap.TreeExplainer`) | Exact local feature attribution for tree ensembles on every scored transaction |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn | Async-ready REST API, strict request/response validation, auto-generated OpenAPI (`/docs`) |
| **Database / ORM** | SQLAlchemy 2.0 + SQLite (PostgreSQL-ready) | Persists scored transactions, analyst reviews, and batch scoring jobs |
| **Frontend UI** | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide | Fast, modular, strictly typed enterprise Risk Console |
| **Testing & DevOps** | Pytest, FastAPI `TestClient`, Docker, Nginx | Automated API verification and containerized two-service deployment |

---

## 5. How It Finds Fraud (Detection Logic & Pipeline)

FraudShield AI detects fraud through a **3-stage intelligence pipeline**:

### Stage 1: Leakage-Free Feature Engineering (`ml/features.py`)
Raw fields alone aren't enough to spot behavioral anomalies. Both training (`ml/train.py`) and live API inference (`backend/app/services/inference.py`) convert raw inputs into **16 engineered signals**, computed strictly causally (using only prior transactions):

1. **Monetary & Relative Value Signals:**
   - `amt` & `amt_log` (`log1p(amt)`)
   - `amt_to_cat_avg_ratio`: Transaction amount divided by the training-set average for that merchant category (e.g., `$950` at `grocery_pos` vs `$950` at `travel`).
   - `amt_to_card_avg_ratio`: Transaction amount divided by that specific cardholder's prior expanding average spend.
2. **Behavioral Velocity Signals (Causal Binary Search per Card):**
   - `tx_count_1h`: Number of prior transactions on the same card in the past 60 minutes.
   - `tx_count_24h`: Number of prior transactions on the same card in the past 24 hours.
   - `time_since_last_tx_min`: Minutes elapsed since the card's immediately preceding transaction (detects rapid card-testing bursts).
3. **Temporal Risk Signals:**
   - `trans_hour` (0–23), `day_of_week` (0–6), `is_weekend`
   - `is_night`: Flag for `00:00–05:59`, where card-not-present fraud spikes sharply.
4. **Geospatial & Demographic Signals:**
   - `geo_distance_km`: Great-circle **Haversine distance** between cardholder home coordinates (`lat`, `long`) and merchant coordinates (`merch_lat`, `merch_long`).
   - `city_pop_log`, `cardholder_age`, `category`, `gender`.

### Stage 2: Model Benchmarking & Selection (`ml/train.py`)
The pipeline splits the `786,431` training rows chronologically (`80%` train / `20%` validation), benchmarks three candidate algorithms using **PR-AUC (Precision-Recall AUC)**—the gold standard for rare-event fraud detection—and tunes the optimal F1 operating threshold:

| Candidate Model | Val PR-AUC | Val ROC-AUC | Val Precision | Val Recall | Val F1 | Tuned Threshold |
| --- | --- | --- | --- | --- | --- | --- |
| **XGBoost (Selected)** | **0.9256** | **0.9985** | **90.18%** | **84.52%** | **0.8726** | **0.9409** |
| Random Forest | 0.8835 | 0.9973 | 86.26% | 76.08% | 0.8085 | 0.8872 |
| Logistic Regression | 0.2522 | 0.9627 | 32.39% | 68.07% | 0.4389 | 0.8996 |

The winning **XGBoost** model is refitted on all `786,431` training rows and evaluated on the untouched **262,144 future hold-out transactions**:
- **ROC-AUC:** `0.9987`
- **PR-AUC:** `0.9165`
- **Precision:** `86.49%`
- **Recall:** `83.65%`
- **F1 Score:** `0.8505`
- **False Positive Rate:** `0.069%` (only `179` false alerts out of `260,774` legitimate transactions; `1,146` frauds caught out of `1,370`).

**Top Global Risk Signals Learned by XGBoost** (from `artifacts/model_metadata.json`):
1. `Merchant Category` (`53.39%` relative importance)
2. `Transaction Amount ($)` & `Log Transaction Amount` (`29.55%` combined)
3. `Late-Night Window (00:00–05:59)` & `Hour of Day` (`7.26%` combined)
4. `Amount vs. Category Average` (`3.59%`)
5. `1-Hour Card Velocity` & `Amount vs. Cardholder Average` (`2.34%` combined)

### Stage 3: SHAP Explainability + Hybrid Policy Engine (`backend/app/services/`)
Raw ML probabilities alone are converted into clear decisions and human explanations:

1. **SHAP Attribution (`inference.py`):** Runs `shap.TreeExplainer` on the transformed feature vector, sums one-hot encoded categorical contributions back to their parent feature (so analysts see `"Merchant Category (shopping_net)"` rather than raw column codes), and ranks the top 6 drivers increasing or decreasing fraud risk.
2. **Deterministic Policy Engine (`rule_engine.py`):**
   - **BLOCK** (`Critical` / `High` risk): Triggered when probability $\ge$ `block_threshold` (`0.9409`), *or* when a compound velocity + geospatial rule fires (`probability >= 0.55` AND `tx_count_1h >= 5` AND `geo_distance_km >= 80`).
   - **CHALLENGE** (`Medium` risk): Triggered when `probability >= 0.30` (`review_threshold`) — routes transaction to step-up 3DS/OTP verification and analyst review.
   - **APPROVE** (`Low` risk): Triggered when `probability < 0.30` — frictionless approval.
   - Attaches clear reason strings (e.g., *"Late-night authorization window (02:00)"*, *"Elevated 1-hour velocity (4 prior card txns)"*).

---

## 6. How It Works End-to-End (System Flow)

### Startup Flow (`backend/app/main.py`)
1. FastAPI initializes SQLAlchemy tables (`scored_transactions`, `analyst_reviews`, `batch_jobs`) in `fraudshield.db`.
2. `FraudInferenceService.load()` loads `artifacts/fraud_model_latest.joblib`, `artifacts/model_metadata.json`, and builds the `shap.TreeExplainer` once in memory.
3. If the database is empty, `seed_initial_transactions()` scores and inserts 36 real Kaggle hold-out transactions (`artifacts/seed_transactions.json`) so the Overview and Case Queue are immediately populated.

### Live Scoring Flow (`POST /api/v1/score`)
1. Client or React UI sends transaction JSON to `/api/v1/score`.
2. Pydantic validates ranges and types (`amt > 0`, `0 <= trans_hour <= 23`, etc.).
3. `build_single_feature_row()` computes derived features (`amt_log`, `is_night`, `amt_to_cat_avg_ratio`, Haversine distance if coordinates provided).
4. XGBoost predicts `fraud_probability`, `evaluate_policy()` assigns `APPROVE` / `CHALLENGE` / `BLOCK`, and `TreeExplainer` computes top 6 `shap_drivers`.
5. If `persist=true`, the transaction and an `open` `AnalystReview` record are saved to SQLite.
6. Response returns in milliseconds with `X-Request-ID` and `X-Process-Time-Ms` headers.

### Batch CSV Scoring Flow (`POST /api/v1/score/batch`)
1. User uploads a `.csv` file (up to 10,000 rows; must include `amt` and `category`).
2. `score_batch_dataframe()` vectorizes feature engineering and scoring across all rows simultaneously.
3. Summary metrics (`blocked_count`, `challenged_count`, `approved_count`, `flagged_exposure_usd`) are saved as a `BatchJob` record, and the UI displays sorted results plus a downloadable scored CSV.

### Analyst Triage Flow (`GET /api/v1/cases` & `PATCH /api/v1/cases/{id}/review`)
1. Analysts filter alerts by decision (`BLOCK`, `CHALLENGE`, `APPROVE`), review status (`open`, `confirmed_fraud`, `false_positive`, `escalated`), or search text.
2. Selecting a row opens the Case Inspector with geospatial distance, 1h/24h velocity, and SHAP attribution bars.
3. Submitting a disposition updates the `analyst_reviews` table and recalculates Overview KPIs.

---

## 7. Project Structure & Key Files

```text
FraudSheild.AI/
├── PRD.md                              # Product Requirements Document
├── PROJECT_GUIDE.md                    # This complete explanation & architecture guide
├── README.md                           # Quickstart & benchmark summary
├── docker-compose.yml                  # Multi-container orchestration (Backend + Frontend)
├── .gitignore                          # Excludes raw Kaggle CSVs, DB files, node_modules
│
├── ml/                                 # Offline ML pipeline
│   ├── download_data.py                # Fetches Kaggle Sparkov zip & splits chronologically
│   ├── features.py                     # Shared causal behavioral + geospatial features
│   └── train.py                        # Benchmarks LogReg/RF/XGBoost & exports artifacts
│
├── artifacts/                          # Committed lightweight production model assets
│   ├── fraud_model_latest.joblib       # Trained XGBoost pipeline + category baselines (0.53 MB)
│   ├── model_metadata.json             # Hold-out metrics, threshold curve, feature weights
│   ├── sample_batch_transactions.csv   # 100 hold-out rows for testing Batch CSV scoring
│   └── seed_transactions.json          # 36 hold-out rows for initial DB population
│
├── backend/                            # FastAPI + SQLAlchemy service
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── app/
│   │   ├── main.py                     # App entrypoint, CORS, middleware, lifespan
│   │   ├── core/                       # Settings (Pydantic BaseSettings) & logging
│   │   ├── db/                         # SQLAlchemy ORM models, session, seeding
│   │   ├── schemas/                    # Pydantic v2 request/response contracts
│   │   ├── services/                   # Inference + SHAP + deterministic policy rules
│   │   └── api/v1/                     # health, score, cases, analytics, model routers
│   └── tests/
│       └── test_api.py                 # 6-test Pytest suite covering all API workflows
│
└── frontend/                           # React 18 + Vite + TypeScript + Tailwind UI
    ├── Dockerfile & nginx.conf
    ├── package.json & tsconfig.json
    └── src/
        ├── App.tsx                     # Root state & navigation controller
        ├── api/client.ts               # Typed Fetch wrapper for /api/v1/*
        ├── types/fraud.ts              # TypeScript interfaces matching backend schemas
        ├── components/                 # Layout, ScoreGauge, ShapChart, RiskBadge
        └── pages/
            ├── OverviewPage.tsx        # KPI cards, histogram, category risk, recent alerts
            ├── LiveScoringPage.tsx     # Transaction simulator, presets, gauge & SHAP bars
            ├── CaseQueuePage.tsx       # Filterable triage table & analyst disposition panel
            ├── BatchScoringPage.tsx    # CSV upload, summary stats & scored CSV export
            └── ModelLabPage.tsx        # Model comparison, confusion matrix, threshold slider
```

---

## 8. How to Run & Verify

### Local Development
```powershell
# 1. Start the FastAPI backend
cd c:\Users\kashy\OneDrive\Desktop\code\FraudSheild.AI
uvicorn backend.app.main:app --reload --port 8000

# 2. Start the React frontend (in a second terminal)
cd c:\Users\kashy\OneDrive\Desktop\code\FraudSheild.AI\frontend
npm run dev
```
- **Frontend Risk Console:** `http://localhost:5173`
- **Backend Swagger OpenAPI:** `http://127.0.0.1:8000/docs`

### Automated Verification
```powershell
# Run backend API & ML inference tests (6/6 passing)
pytest -v backend/tests/test_api.py

# Verify TypeScript types & production bundle
cd frontend
npm run build
```

### Docker Deployment
```powershell
docker compose up --build
```
- **UI:** `http://localhost:3000`
- **API:** `http://localhost:8000`
