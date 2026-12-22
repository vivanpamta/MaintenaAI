# MaintenaAI — AI-Powered Predictive Maintenance System

**MaintenaAI** is a full-stack, AI-powered predictive maintenance platform built on the **UCI AI4I 2020 Predictive Maintenance Dataset** (Dataset ID `601`, `10,000` records, `3.39%` failure rate). It trains and compares four binary classification models, selects the final pipeline using validation F2-score, serves real-time machine failure probabilities via **FastAPI**, persists prediction history in **SQLite/PostgreSQL (SQLAlchemy)**, and visualizes fleet health trends in **React + Vite + Tailwind CSS v4 + Recharts**.

> **Project Status:** Core ML pipeline (Phases 2A–3E), FastAPI backend (Phases 4A–4D), React frontend (Phases 5A–5E), deployment configuration, and automated backend/ML test suites are complete. Live in production on **Vercel** and **Render**, and runnable locally with SQLite.

### Live Deployment

- **Frontend (Vercel):** https://maintena-ai.vercel.app
- **Backend API Documentation (Swagger UI):** https://maintenaai-backend.onrender.com/docs
- **Health Endpoint:** https://maintenaai-backend.onrender.com/api/health

*(Note: If the Render free-tier backend has spun down due to inactivity, the first request may take a few seconds to wake the service.)*

---

## Table of Contents

1. [Main Features](#main-features)
2. [Machine Learning Pipeline & Evaluation](#machine-learning-pipeline--evaluation)
3. [Technology Stack](#technology-stack)
4. [Architecture Overview](#architecture-overview)
5. [Project Folder Structure](#project-folder-structure)
6. [Prerequisites](#prerequisites)
7. [Installation & Local Setup](#installation--local-setup)
8. [Environment Variables](#environment-variables)
9. [Running Locally](#running-locally)
10. [Database Schema & Management](#database-schema--management)
11. [API Reference](#api-reference)
12. [Testing & Verification](#testing--verification)
13. [Current Limitations](#current-limitations)
14. [Production Cloud Deployment Architecture](#production-cloud-deployment-architecture)

---

## Main Features

1. **Dashboard (`/`)**
   - Displays database-derived KPI cards: **Total Machines**, **Total Predictions**, **Predicted Failures**, **Predicted Healthy**, and **Overall Failure Rate**.
   - Interactive Recharts visualization for chronological daily prediction trends (`7D` / `14D` / `30D`), per-machine reliability breakdown, and latest prediction activity.

2. **New Prediction (`/predict`)**
   - Validated 6-sensor input form (`Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`) with optional registered machine linking (auto-fills machine `Type` while still allowing ad-hoc predictions).
   - Fetches sensor units, descriptions, model name, and decision threshold dynamically from `/api/reference`, prevents duplicate in-flight submissions, displays failure probability vs. threshold (`0.2900`), dynamically engineered features, backend interpretation text, and persists successful runs automatically.

3. **Machines (`/machines`)**
   - Lists registered industrial machine assets (`L`, `M`, `H`) with machine-type filtering, prediction counts, per-machine historical reliability analytics, and individual machine detail views (`GET /api/machines/{machine_id}`).

4. **Prediction History (`/history`)**
   - Paginated, newest-first audit log of persisted predictions with `machine_id` and `predicted_label` (`Healthy` / `Failure`) filters, preserved filter/page state when returning from details, and individual prediction inspection (`GET /api/predictions/{prediction_id}`).

*(Note: Offline ML comparison reports and plots are generated in `ml/reports/`. Dedicated in-app pages for offline ML experiment charts, raw 10,000-row UCI CSV browsing, and authentication are not implemented UI routes.)*

---

## Machine Learning Pipeline & Evaluation

- **Dataset:** Official UCI AI4I 2020 Predictive Maintenance Dataset (UCI ID `601`, `ml/data/raw/ai4i2020.csv`, `10,000 × 14`, target `Machine failure`, `SHA-256: ffc3c28f35b1a1636eacd2bf46aca0ff5e795b4a8eb934309c5819079e9b5a18`).
- **Leakage Prevention & Stratified Splitting:** Identifiers (`UID`, `Product ID`) and post-hoc failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded before splitting. Data is split once with `random_state = 42` into **60% train (`6,000`, `203` failures) / 20% validation (`2,000`, `68` failures) / 20% untouched test (`2,000`, `68` failures)**.
- **Feature Engineering (`DomainFeatureEngineer`):** Compared the 6 original inputs against an 8-feature pipeline adding two derived numerical features inside scikit-learn:
  - `temp_diff_k = Process temperature - Air temperature`
  - `power_proxy_w = Torque * Rotational speed` *(Torque × Rotational speed)*
- **Preprocessing (`ColumnTransformer`, fitted strictly on training data):**
  - Categorical (`Type`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
  - Numeric (`Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`, `temp_diff_k`, `power_proxy_w`): `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Class Imbalance & Threshold Tuning:** Compared unweighted training against balanced sample weights (`compute_sample_weight("balanced", y_train)`) and tuned validation probability thresholds using **F2-score** (`beta = 2`, prioritizing failure recall over false-alarm precision).

### Validation Model Comparison (`n = 2,000`, `68` Failures, Unweighted 8-Feature Pipelines)

| Model | 6-Feat Baseline PR-AUC | 8-Feat PR-AUC | Best-F2 Threshold | Precision | Recall | F1-Score | F2-Score | Errors (`FN` / `FP`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Selected)* | 0.7679 | 0.8468 | **0.2900** | 0.8689 | 0.7794 | **0.8217** | **0.7958** | `15` / `8` |
| Gradient Boosting | 0.7449 | **0.8700** | 0.1045 | 0.6914 | **0.8235** | 0.7517 | 0.7932 | `12` / `25` |
| Decision Tree | 0.3640 | 0.4997 | 0.5000 | 0.7377 | 0.6618 | 0.6977 | 0.6757 | `23` / `16` |
| Logistic Regression | 0.4054 | 0.4693 | 0.1145 | 0.3014 | 0.6471 | 0.4112 | 0.5263 | `24` / `102` |

*(Balanced sample weighting lowered validation F2 and PR-AUC on both ensembles — Weighted Random Forest reached `F2 = 0.7831` and Weighted Gradient Boosting `F2 = 0.7463` — so unweighted Random Forest was selected under the validation F2 rule.)*

### Final Selected Model (`backend/artifacts/best_model.joblib`)

- **Classifier:** Unweighted `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)` wrapped inside the full `DomainFeatureEngineer` → `ColumnTransformer` → classifier pipeline (`SHA-256: a4cdd9a9d59a4afe14d89c327f1273d5732a7281852233be8874e007d0785290`).
- **Decision Threshold:** `0.2900` (loaded at runtime from `backend/artifacts/model_metadata.json`).
- **Validation Metrics (`n = 2,000`):** Accuracy `0.9885`, Precision `0.8689`, Recall `0.7794`, F1 `0.8217`, F2 `0.7958`, ROC-AUC `0.9622`, PR-AUC `0.8468` (`TP=53, FN=15, FP=8, TN=1924`).
- **Untouched Test Metrics (`n = 2,000`):** Accuracy `0.9890`, Precision `0.8485`, Recall `0.8235`, F1 `0.8358`, F2 `0.8284`, ROC-AUC `0.9638`, PR-AUC `0.8656` (`TP=56, FN=12, FP=10, TN=1922`).

---

## Technology Stack

- **Frontend:** React `19`, Vite `6`, JavaScript (JSX), Tailwind CSS v4 (`@tailwindcss/vite`), React Router v7, Recharts, Lucide React
- **Backend:** Python `3.12.3` (pinned in `.python-version`), FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, SQLAlchemy `2.x`
- **Machine Learning & Data:** Scikit-learn `1.6.1`, Pandas `2.3.3`, NumPy `2.2.6`, Joblib `1.6.0`, Matplotlib, Seaborn, `ucimlrepo`, `requests`
- **Local Database:** SQLite (`backend/maintena.db`, with `PRAGMA foreign_keys=ON`)
- **Production Database Support:** PostgreSQL via `psycopg[binary]` (`>=3.2.0,<4.0.0`) with automatic `postgres://` / `postgresql://` URL normalization and `pool_pre_ping=True`
- **Testing:** Pytest, FastAPI `TestClient` (`httpx`)

---

## Architecture Overview

```text
┌─────────────────────────┐      HTTP / JSON        ┌─────────────────────────────────────┐
│  React + Vite Frontend  │ ──────────────────────► │           FastAPI Backend           │
│  Local: localhost:5173  │                         │  api/routes -> schemas -> services  │
│  Prod: Vercel SPA       │ ◄────────────────────── │  Startup lifespan: best_model.joblib│
└─────────────────────────┘                         └──────────────────┬──────────────────┘
                                                                       │ SQLAlchemy 2 ORM
                                                                       ▼
                                                    ┌─────────────────────────────────────┐
                                                    │  SQLite (backend/maintena.db local) │
                                                    │  or PostgreSQL (via DATABASE_URL)   │
                                                    └─────────────────────────────────────┘
```

- **Backend Layer Flow (`backend/app/`):** Requests flow through `api/routes/` → `schemas/` (strict Pydantic validation with `extra="forbid"`, boolean rejection, and finite-float checks) → `services/` (`PredictionService`, `PersistenceService`, `AnalyticsService`) → `db/` (SQLAlchemy models and scoped sessions).
- **Startup Model Loading:** FastAPI's `lifespan` loads `best_model.joblib` and `model_metadata.json` once into `app.state.prediction_service`, injecting the repository root onto `sys.path` so `ml.scripts.feature_experiments.DomainFeatureEngineer` unpickles cleanly. A custom `RequestValidationError` handler sanitizes `NaN`/`Infinity` floats safely in HTTP `422` JSON responses.
- **Frontend Layer Flow (`frontend/src/`):** Organized into `layouts/` (responsive dark-navy `Sidebar`, mobile drawer, sticky `TopHeader`, `AppLayout`), `pages/` (`DashboardPage`, `PredictPage`, `MachinesPage`, `HistoryPage`, `NotFoundPage`), `components/` (`ui/`, `dashboard/`, `prediction/`, `machines/`, `history/`), and `api/` (`config.js`, `client.js`, and domain modules with `AbortController` request cancellation).

---

## Project Folder Structure

```text
MaintenaAI/
├── .env.example                     # Root environment variable template
├── .gitignore
├── .python-version                  # Pinned Python version (3.12.3)
├── README.md
├── backend/
│   ├── requirements.txt             # Production API, DB, and pinned ML runtime packages
│   ├── artifacts/
│   │   ├── best_model.joblib        # Serialized 8-feature Random Forest Pipeline
│   │   └── model_metadata.json      # Threshold (0.29), feature specs, and eval metrics
│   ├── app/
│   │   ├── main.py                  # FastAPI app, lifespan loader, CORS, routers
│   │   ├── api/routes/              # health, predict, machines, predictions, analytics
│   │   ├── core/config.py           # Pydantic Settings and database URL normalization
│   │   ├── db/                      # database.py, models.py, seed.py, init_db.py
│   │   ├── schemas/                 # prediction.py, machine.py, analytics.py
│   │   └── services/                # prediction_service, persistence_service, analytics_service
│   └── tests/                       # 39 automated backend API, DB, and persistence tests
├── ml/
│   ├── requirements-ml.txt          # Inherits backend/requirements.txt + ucimlrepo
│   ├── data/raw/ai4i2020.csv        # Original UCI AI4I 2020 dataset (10,000 rows)
│   ├── reports/                     # EDA, Phase 3A-3E JSON/Markdown reports & 23 PNGs
│   ├── scripts/                     # download_data, eda, prepare_data, train_models,
│   │                                # feature_experiments, threshold_tuning, finalize_model
│   └── tests/                       # 17 automated ML pipeline & artifact tests
└── frontend/
    ├── index.html
    ├── package-lock.json
    ├── package.json
    ├── vercel.json                  # SPA rewrite rules for Vercel deployment
    ├── vite.config.js
    └── src/
        ├── App.jsx
        ├── index.css
        ├── main.jsx
        ├── api/                     # config.js, client.js, dashboard, prediction, machines, predictions
        ├── components/              # ui/, dashboard/, prediction/, machines/, history/
        ├── layouts/                 # AppLayout, Sidebar, TopHeader, navItems
        ├── pages/                   # DashboardPage, PredictPage, MachinesPage, HistoryPage, NotFoundPage
        └── utils/formatters.js
```

---

## Prerequisites

- **Python:** `3.12+` (`3.12.3` pinned in `.python-version`)
- **Node.js & npm:** Node `24+` (verified with `v24.6.0`) and npm `11+`

---

## Installation & Local Setup

Run all Python commands from the **repository root** (`D:\Projects\MaintenaAI`) so both `backend` and `ml.scripts.feature_experiments` (needed to unpickle `best_model.joblib`) resolve on `sys.path`.

### 1. Environment File Setup

Copy `.env.example` to `.env` in the repository root:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS (Bash):**
  ```bash
  cp .env.example .env
  ```

*(Optional)* Create `frontend/.env.local` if overriding `VITE_API_BASE_URL` locally.

### 2. Python Virtual Environment & Dependencies

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install -r backend/requirements.txt
  ```
- **Linux / macOS (Bash):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r backend/requirements.txt
  ```

*(To install `ucimlrepo` alongside the runtime stack for re-downloading the raw dataset or running full ML scripts, install `pip install -r ml/requirements-ml.txt` instead — `ml/requirements-ml.txt` inherits `-r ../backend/requirements.txt` so pinned ML versions stay identical. `backend/requirements.txt` includes `matplotlib`, `seaborn`, and `requests` because `joblib.load()` imports `ml.scripts.feature_experiments`, which references ML experiment and dataset utilities at module import time.)*

### 3. Initialize the Local Database

FastAPI does **not** create or seed tables automatically on startup. Run the idempotent initializer once before calling database-backed endpoints:

```bash
python -m backend.app.db.init_db
```

*(Pass `--no-seed` to create tables without inserting the 6 sample `L`/`M`/`H` machines.)*

### 4. Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Environment Variables

Do **not** commit `.env` or database credentials. Use [`.env.example`](.env.example) as the reference template.

### Backend (Repository Root `.env`)

| Variable | Purpose | Required | Default / Example |
| :--- | :--- | :--- | :--- |
| `APP_ENV` | Runtime environment label (`development` or `production`) | Optional | `development` |
| `DATABASE_URL` | SQLAlchemy database URL (`postgres://` and `postgresql://` auto-normalize to `postgresql+psycopg://`) | Optional locally; Required on Render for persistent storage | `sqlite:///./backend/maintena.db` *(code fallback resolves absolute path via `REPO_ROOT`)* |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins allowed by FastAPI | Optional locally; Required on Render for Vercel frontend | `http://localhost:5173,http://127.0.0.1:5173` |
| `ARTIFACTS_DIR` | Directory containing `best_model.joblib` and `model_metadata.json` | Optional | `backend/artifacts` |
| `RAW_DATA_PATH` | Path to raw UCI AI4I 2020 CSV dataset | Optional | `ml/data/raw/ai4i2020.csv` |

### Frontend (`frontend/.env.local` or Vercel Environment Variables)

| Variable | Purpose | Required | Default / Example |
| :--- | :--- | :--- | :--- |
| `VITE_API_BASE_URL` | FastAPI backend base URL (baked into bundle at `npm run build` time; no trailing slash) | Optional locally; Required on Vercel | `http://localhost:8000` *(Vercel: `https://maintenaai-backend.onrender.com`)* |

---

## Running Locally

Open two terminals in the repository root (`D:\Projects\MaintenaAI`):

**Terminal 1 — Backend (FastAPI on port `8000`, with `.venv` activated):**

```bash
uvicorn backend.app.main:app --reload --port 8000
```

**Terminal 2 — Frontend (Vite on port `5173`):**

```bash
cd frontend
npm run dev
```

- **Frontend URL:** `http://localhost:5173`
- **Backend Health Check:** `http://127.0.0.1:8000/api/health`
- **Local Swagger UI:** `http://127.0.0.1:8000/docs`

---

## Database Schema & Management

Defined in `backend/app/db/models.py` via SQLAlchemy 2 ORM:

- **`machines`:** Registered machine assets containing `id` (PK), `machine_code` (unique, indexed), `name`, `machine_type` (`CHECK IN ('L', 'M', 'H')`), `is_seed` (boolean flag marking the 6 deterministic seed machines), and `created_at` (UTC timestamp).
- **`prediction_history`:** Persisted ML predictions containing `id` (PK), nullable `machine_id` (`ForeignKey("machines.id", ondelete="SET NULL")`, indexed — supports ad-hoc predictions when `null` and retains history if a machine is deleted), the 6 raw sensor inputs (`machine_type`, `air_temperature`, `process_temperature`, `rotational_speed`, `torque`, `tool_wear`), `failure_probability`, `predicted_label` (`0` or `1`), `classification_threshold`, `model_name`, and `predicted_at` (UTC timestamp, indexed for newest-first sorting and date trend aggregation).
- **Dynamic Engineered Features:** `temp_diff_k` and `power_proxy_w` are derived dynamically during inference in `PredictionService` rather than stored as separate columns in `prediction_history`.
- **SQLite Location & Initialization:** When `DATABASE_URL` uses `.env.example` (`sqlite:///./backend/maintena.db`) and commands run from the repository root, the local SQLite database resides at `backend/maintena.db` (if `DATABASE_URL` is unset, `config.py` resolves that same path automatically via `REPO_ROOT`). Initialize or re-verify tables safely without deleting existing data using:
  ```bash
  python -m backend.app.db.init_db
  ```

---

## API Reference

All routes are mounted under `/api` (interactive Swagger docs are available at `/docs`):

| Method & Path | Description | Key Parameters / Request Body | Response / Status Codes |
| :--- | :--- | :--- | :--- |
| `GET /api/health` | Service availability status | — | `200`: `status`, `service`, `environment` |
| `POST /api/predict` | Validate sensors, run ML pipeline, and save prediction | JSON body (`extra="forbid"`): `Type` (`L`\|`M`\|`H`), `Air temperature` (`>0`), `Process temperature` (`>0`), `Rotational speed` (`>0`), `Torque` (`>=0`), `Tool wear` (`>=0`), optional `machine_id` (`>0`) | `200`: probability, label, threshold, `engineered_features`, `interpretation`, `prediction_id`, `predicted_at`; `404` (bad `machine_id`), `422`, `500`, `503` |
| `GET /api/machines` | List registered machines ordered by ID | Optional query: `machine_type` (`L`\|`M`\|`H`) | `200`: `items` (with `prediction_count`), `total`; `422` |
| `GET /api/machines/{machine_id}` | Retrieve one machine and summary counts | Path: `machine_id` (`>0`) | `200`: machine metadata + `prediction_count`, `failure_count`, `latest_prediction_at`; `404`, `422` |
| `GET /api/predictions` | Paginated prediction history (newest first) | Optional query: `machine_id` (`>0`), `predicted_label` (`0`\|`1`), `page` (`>=1`), `page_size` (`1..100`, default `20`) | `200`: `items`, `total`, `page`, `page_size`, `total_pages`, `has_next`, `has_prev`; `422` |
| `GET /api/predictions/{prediction_id}` | Retrieve one persisted prediction record | Path: `prediction_id` (`>0`) | `200`: stored sensor values, prediction output, machine metadata, `predicted_at`; `404`, `422` |
| `GET /api/analytics/summary` | Dashboard KPI aggregates from database | — | `200`: `total_machines`, `total_predictions`, `predicted_failures`, `predicted_healthy`, `failure_rate`, `latest_prediction_at`, `machines_by_type` |
| `GET /api/analytics/trends` | Chronological daily prediction/failure counts | Optional query: `start_date`, `end_date` (`YYYY-MM-DD`), `days` (`1..365`, default `14`) | `200`: `start_date`, `end_date`, `total_days`, zero-filled `items`; `422` |
| `GET /api/analytics/machines` | Per-machine reliability statistics | — | `200`: `items` (includes 0-prediction machines), `total_machines` |
| `GET /api/reference` | Loaded model metadata and sensor specifications | — | `200`: `model_name`, `classification_threshold`, `supported_machine_types`, `sensor_features`; `503` |

---

## Testing & Verification

### Verified Automated Results

- **Backend test suite (`backend/tests`):** **`39` passed** (`test_predict_api.py`, `test_database.py`, `test_api_persistence.py`, `test_analytics_api.py`)
- **ML pipeline test suite (`ml/tests`):** **`17` passed** (`test_data_preparation.py`, `test_train_models.py`, `test_feature_experiments.py`, `test_threshold_tuning.py`, `test_finalize_model.py`)
- **Combined Pytest run:** **`56` passed**
- **Frontend production build (`npm run build`):** **Passed** (`frontend/dist/` generated; main JS bundle `734.68 kB` triggers Vite's `>500 kB` chunk-size warning due to Recharts)
- **Frontend automated unit tests:** **Not configured** — `frontend/package.json` defines `dev`, `build`, and `preview` scripts only (no Jest, Vitest, or Playwright suite).

### Run Commands

Run Pytest from the repository root with `.venv` activated:

```bash
# Backend API, persistence, database, and analytics tests
pytest backend/tests -v

# ML preparation, experiment, threshold, and artifact tests
pytest ml/tests -v

# Combined backend + ML test suite
pytest backend/tests ml/tests -v
```

Verify the frontend production build:

```bash
cd frontend
npm run build
```

---

## Current Limitations

- **No Authentication or Rate Limiting:** All API routes are publicly accessible without user accounts, tokens, or request rate limiting; intended for portfolio/demonstration use rather than multi-tenant production.
- **No Machine CRUD API Endpoints:** Registered machines can be listed and inspected via `GET /api/machines`, while creation relies on `backend/app/db/init_db.py` / `seed.py` (no `POST`, `PUT`, `PATCH`, or `DELETE /api/machines` endpoints).
- **No Database Migration Tooling:** Tables are created using SQLAlchemy's `Base.metadata.create_all` in `init_db.py` rather than Alembic migrations.
- **Prediction History vs. Immediate Inference Payload:** `POST /api/predict` returns dynamically computed `engineered_features` and `interpretation`, whereas `prediction_history` stores only the 6 raw sensor inputs and outputs, so `GET /api/predictions/{prediction_id}` omits those derived fields.
- **No Automated Frontend Test Suite:** Backend and ML behavior are covered by 56 Pytest checks, while frontend verification relies on `npm run build` and manual browser checks; additionally, the Vite production bundle (`734.68 kB`) triggers a chunk-size warning (>500 kB) from bundling Recharts in the main chunk.
- **Repository-Root Unpickling Coupling:** Loading `backend/artifacts/best_model.joblib` requires both `backend/` and `ml/` directories to be present (with repository root importable) because the serialized pipeline imports `ml.scripts.feature_experiments.DomainFeatureEngineer`.
- **Render Free-Tier Storage & Cold Starts:** SQLite on Render's free filesystem is ephemeral across restarts/redeploys; attach an external PostgreSQL database (`DATABASE_URL`) for durable history, and expect brief spin-up latency after free-tier inactivity.

---

## Production Cloud Deployment Architecture

```text
[ Vercel (React + Vite SPA) ] ──(HTTPS JSON)──► [ Render (FastAPI + scikit-learn) ] ──► [ PostgreSQL / DB ]
    frontend/vercel.json                            Root: . (repo root)                    via DATABASE_URL
```

### Backend — Render

- **Live Swagger Docs:** https://maintenaai-backend.onrender.com/docs
- **Root Directory:** `.` *(repository root — required so `backend/artifacts/best_model.joblib` resolves `ml.scripts.feature_experiments`)*
- **Build Command:** `pip install -r backend/requirements.txt`
- **Database Initialization (Pre-Deploy Command or Render Shell):** `python -m backend.app.db.init_db`
- **Start Command:** `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`
- **Environment Variables:** `APP_ENV=production`, `DATABASE_URL` (PostgreSQL connection URL for durable storage), and `ALLOWED_ORIGINS=https://maintena-ai.vercel.app`.

### Frontend — Vercel

- **Live App:** https://maintena-ai.vercel.app
- **Root Directory:** `frontend`
- **Framework Preset:** Vite
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **SPA Routing:** Configured in [`frontend/vercel.json`](frontend/vercel.json) to rewrite `/`, `/predict`, `/machines`, and `/history` requests to `/index.html`.
- **Environment Variable:** `VITE_API_BASE_URL=https://maintenaai-backend.onrender.com` *(baked in at build time; no trailing slash)*.
