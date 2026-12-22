# MaintenaAI — AI-Powered Predictive Maintenance System

An end-to-end predictive maintenance web application built on the **UCI AI4I 2020 Predictive Maintenance Dataset** (ID `601`, `10,000` records, `3.39%` failure rate). MaintenaAI trains and compares four binary classification models, selects the final pipeline using validation F2-score, serves real-time failure probability predictions via **FastAPI**, persists prediction history in **SQLite/PostgreSQL (SQLAlchemy)**, and visualizes fleet analytics in **React + Vite + Tailwind CSS v4 + Recharts**.

---

## Live Demo

- **Frontend (Vercel):** https://maintena-ai.vercel.app
- **Backend (Render):** https://maintenaai-backend.onrender.com
- **API Documentation (Swagger UI):** https://maintenaai-backend.onrender.com/docs
- **Health Endpoint:** https://maintenaai-backend.onrender.com/api/health

*(Note: If the Render free-tier backend has spun down due to inactivity, the first request may take a few seconds to wake the service.)*

---

## Implemented Features

1. **Dashboard (`/`)** — Database-derived KPI cards (`Total Machines`, `Total Predictions`, `Predicted Failures`, `Predicted Healthy`, `Overall Failure Rate`), stacked daily prediction trends (`7D` / `14D` / `30D`), per-machine breakdown, and latest prediction activity.
2. **New Prediction (`/predict`)** — Validated 6-sensor input form with optional registered machine linking, failure probability vs. decision threshold comparison, derived pipeline features, backend interpretation, and automatic history persistence.
3. **Machines (`/machines`)** — Registered industrial asset inventory (`L`, `M`, `H`) with type filtering, per-machine historical prediction analytics, and individual machine detail views.
4. **Prediction History (`/history`)** — Paginated, newest-first audit log of persisted predictions with machine and outcome filtering plus individual record inspection.

*(Note: ML model comparison plots and evaluation reports are generated in `ml/reports/`. Dedicated in-app pages for offline ML experiment comparison, raw 10,000-row UCI CSV browsing, and user authentication are potential future extensions rather than currently implemented UI routes.)*

---

## ML Workflow, Preprocessing & Model Selection

- **Dataset:** Official UCI AI4I 2020 Predictive Maintenance Dataset (UCI ID `601`, `ml/data/raw/ai4i2020.csv`, `10,000 × 14`, target `Machine failure`, `SHA-256: ffc3c28f35b1a1636eacd2bf46aca0ff5e795b4a8eb934309c5819079e9b5a18`).
- **Leakage Prevention & Splitting:** Identifiers (`UID`, `Product ID`) and post-hoc failure-mode diagnosis columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded. Data is split once with `random_state = 42` into **60% train (`6,000`) / 20% validation (`2,000`) / 20% untouched test (`2,000`)**.
- **Feature Engineering (`DomainFeatureEngineer`):** Compared the 6 original inputs (`Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`) against an 8-feature set adding two derived features inside the scikit-learn `Pipeline`:
  - `temp_diff_k = Process temperature - Air temperature`
  - `power_proxy_w = Torque * Rotational speed` *(Torque × Rotational speed)*
- **Preprocessing (`ColumnTransformer`, fitted strictly on training data):**
  - Categorical (`Type`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
  - Numeric (`Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`, `temp_diff_k`, `power_proxy_w`): `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Class Imbalance & Threshold Tuning:** Compared unweighted training vs. balanced sample weighting (`compute_sample_weight("balanced", y_train)`) and tuned probability thresholds on validation data using **F2-score** (prioritizing failure recall over precision).

### Validation Model Comparison (`n = 2,000`, `68` Failures, Unweighted 8-Feature Pipelines)

| Model | 6-Feat Baseline PR-AUC | 8-Feat PR-AUC | Best-F2 Threshold | Precision | Recall | F1-Score | F2-Score | Errors (`FN` / `FP`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** *(Selected)* | 0.7679 | 0.8468 | **0.2900** | 0.8689 | 0.7794 | **0.8217** | **0.7958** | `15` / `8` |
| Gradient Boosting | 0.7449 | **0.8700** | 0.1045 | 0.6914 | **0.8235** | 0.7517 | 0.7932 | `12` / `25` |
| Decision Tree | 0.3640 | 0.4997 | 0.5000 | 0.7377 | 0.6618 | 0.6977 | 0.6757 | `23` / `16` |
| Logistic Regression | 0.4054 | 0.4693 | 0.1145 | 0.3014 | 0.6471 | 0.4112 | 0.5263 | `24` / `102` |

*(Balanced sample weighting lowered validation F2 and PR-AUC on both ensembles — Weighted Random Forest reached `F2 = 0.7831` and Weighted Gradient Boosting `F2 = 0.7463` — so unweighted Random Forest was selected by the pre-defined F2 selection rule.)*

### Final Selected Model (`backend/artifacts/best_model.joblib`)

- **Classifier:** Unweighted `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)` wrapped with `DomainFeatureEngineer` → `ColumnTransformer` → classifier.
- **Decision Threshold:** `0.2900` (loaded at runtime from `backend/artifacts/model_metadata.json`).
- **Validation Metrics (`n = 2,000`):** Accuracy `0.9885`, Precision `0.8689`, Recall `0.7794`, F1 `0.8217`, F2 `0.7958`, ROC-AUC `0.9622`, PR-AUC `0.8468` (`TP=53, FN=15, FP=8, TN=1924`).
- **Untouched Test Metrics (`n = 2,000`):** Accuracy `0.9890`, Precision `0.8485`, Recall `0.8235`, F1 `0.8358`, F2 `0.8284`, ROC-AUC `0.9638`, PR-AUC `0.8656` (`TP=56, FN=12, FP=10, TN=1922`).

---

## Tech Stack & Architecture

- **ML:** Python `3.12.3` (pinned in `.python-version`), Scikit-learn `1.6.1`, Pandas `2.3.3`, NumPy `2.2.6`, Joblib `1.6.0`, Matplotlib, Seaborn, `ucimlrepo`, `requests`
- **Backend:** FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, SQLAlchemy `2.x` (SQLite locally, PostgreSQL-compatible via `psycopg[binary]`)
- **Frontend:** React `19`, Vite `6`, Tailwind CSS v4 (`@tailwindcss/vite`), React Router v7, Recharts, Lucide React
- **Testing:** Pytest, FastAPI `TestClient` (`httpx`)

### Backend & Frontend Architecture

- **Backend Request Flow (`backend/app/`):**
  `api/routes/` → `schemas/` (strict Pydantic validation) → `services/` (`PredictionService`, `PersistenceService`, `AnalyticsService`) → `db/` (SQLAlchemy ORM & session factory).
  On startup, FastAPI's `lifespan` loads `best_model.joblib` and `model_metadata.json` once into `app.state.prediction_service`, ensuring `REPO_ROOT` is on `sys.path` so `ml.scripts.feature_experiments.DomainFeatureEngineer` unpickles cleanly. A custom `RequestValidationError` handler sanitizes `NaN`/`Infinity` floats safely in `422` JSON responses.
- **Frontend Structure (`frontend/src/`):**
  - `layouts/`: Responsive dark-navy sidebar & mobile drawer (`Sidebar.jsx`), sticky header (`TopHeader.jsx`), `AppLayout.jsx`, and `navItems.js`.
  - `pages/`: Route views (`DashboardPage.jsx`, `PredictPage.jsx`, `MachinesPage.jsx`, `HistoryPage.jsx`, `NotFoundPage.jsx`).
  - `components/`: Reusable UI primitives (`ui/`) and feature modules (`dashboard/`, `prediction/`, `machines/`, `history/`).
  - `api/`: Centralized `config.js` (`VITE_API_BASE_URL`) and `client.js` (`fetchJson`, `ApiError`) consumed by domain modules (`dashboard.js`, `prediction.js`, `machines.js`, `predictions.js`).

```text
MaintenaAI/
├── .python-version              # Pinned Python version (3.12.3)
├── .env.example                 # Environment variable template
├── ml/                          # Dataset acquisition, EDA, training, tuning & reports
│   ├── requirements-ml.txt      # Extends backend/requirements.txt + ucimlrepo for ML workflows
│   ├── data/raw/ai4i2020.csv
│   ├── reports/                 # Markdown/JSON evaluation reports and PNG plots
│   ├── scripts/
│   └── tests/
├── backend/                     # FastAPI API, SQLAlchemy models, persistence & artifacts
│   ├── requirements.txt         # Production backend + pinned ML inference & runtime dependencies
│   ├── artifacts/               # best_model.joblib & model_metadata.json
│   ├── app/
│   │   ├── api/routes/          # Route handlers under /api
│   │   ├── core/                # Pydantic Settings configuration
│   │   ├── db/                  # Engine/session factory, ORM models, seed & init_db CLI
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   └── services/            # Inference, DB persistence, and SQL aggregation services
│   └── tests/
└── frontend/                    # React + Vite + Tailwind CSS v4 SPA
    ├── vercel.json              # SPA route fallback for Vercel
    ├── package.json
    └── src/
        ├── api/                 # API config, fetch wrapper, and domain modules
        ├── components/          # UI design system + page feature components
        ├── layouts/             # Shell, sidebar, header, navigation metadata
        └── pages/               # Dashboard, Predict, Machines, History, NotFound
```

---

## Database Schema & Behavior

Defined in `backend/app/db/models.py` using SQLAlchemy 2 ORM:

- **`machines`:** Registered industrial machine assets with `id` (PK), `machine_code` (unique, indexed), `name`, `machine_type` (`CHECK IN ('L', 'M', 'H')`), `is_seed` (boolean flag marking deterministic sample machines), and `created_at` (UTC timestamp).
- **`prediction_history`:** Logged predictions with `id` (PK), nullable `machine_id` (`ForeignKey("machines.id", ondelete="SET NULL")`, indexed — supports ad-hoc predictions when `null` and preserves history if a machine record is removed), the six original sensor readings (`machine_type`, `air_temperature`, `process_temperature`, `rotational_speed`, `torque`, `tool_wear`), `failure_probability`, `predicted_label` (`0` or `1`), `classification_threshold`, `model_name`, and `predicted_at` (indexed UTC timestamp used for newest-first pagination and chronological daily trend queries).
- **Dynamic Feature Derivation:** Engineered features (`temp_diff_k`, `power_proxy_w`) are computed dynamically during ML inference in `PredictionService` rather than stored as redundant database columns.
- **Connection Portability:** `backend/app/core/config.py` normalizes `postgres://` and `postgresql://` URLs to `postgresql+psycopg://` for production PostgreSQL while falling back to local SQLite (`backend/maintena.db`) with `PRAGMA foreign_keys=ON` enabled per connection.

---

## API Reference

All routes are served under the `/api` prefix:

| Method & Path | Description | Key Parameters / Request Body | Response / Status Codes |
| --- | --- | --- | --- |
| `GET /api/health` | Service availability status | — | `200`: `status`, `service`, `environment` |
| `POST /api/predict` | Validate sensor inputs, run ML pipeline, and persist result | JSON body: `Type` (`L`\|`M`\|`H`), `Air temperature` (`>0`), `Process temperature` (`>0`), `Rotational speed` (`>0`), `Torque` (`>=0`), `Tool wear` (`>=0`), optional `machine_id` (`>0`) | `200`: probability, label, threshold, `engineered_features`, `interpretation`, `prediction_id`, `predicted_at`; `404` (unknown `machine_id`), `422`, `500`, `503` |
| `GET /api/machines` | List registered machines ordered by ID | Optional query: `machine_type` (`L`\|`M`\|`H`) | `200`: `items` (with `prediction_count`), `total`; `422` |
| `GET /api/machines/{machine_id}` | Retrieve one machine and summary counts | Path: `machine_id` (`>0`) | `200`: machine fields + `prediction_count`, `failure_count`, `latest_prediction_at`; `404`, `422` |
| `GET /api/predictions` | Paginated prediction history (newest first) | Optional query: `machine_id` (`>0`), `predicted_label` (`0`\|`1`), `page` (`>=1`), `page_size` (`1..100`, default `20`) | `200`: `items`, `total`, `page`, `page_size`, `total_pages`, `has_next`, `has_prev`; `422` |
| `GET /api/predictions/{prediction_id}` | Retrieve one stored prediction record | Path: `prediction_id` (`>0`) | `200`: stored sensor inputs, prediction output, machine metadata, timestamp; `404`, `422` |
| `GET /api/analytics/summary` | Dashboard KPI summary from DB | — | `200`: totals, failure rate, `latest_prediction_at`, `machines_by_type` |
| `GET /api/analytics/trends` | Chronological daily prediction/failure counts | Optional query: `start_date`, `end_date` (`YYYY-MM-DD`), `days` (`1..365`, default `14`) | `200`: `start_date`, `end_date`, `total_days`, zero-filled `items`; `422` |
| `GET /api/analytics/machines` | Per-machine reliability & prediction stats | — | `200`: `items` (includes 0-prediction machines), `total_machines` |
| `GET /api/reference` | Loaded model metadata & sensor feature specs | — | `200`: `model_name`, `classification_threshold`, `supported_machine_types`, `sensor_features`; `503` |

---

## Prerequisites

- **Python:** `3.12.3` (pinned in `.python-version`)
- **Node.js & npm:** Node `24+` (verified with `v24.6.0`) and npm `11+`

---

## Local Setup & Running the Application

Run Python commands from the **repository root** (`MaintenaAI/`) so both `backend` and `ml.scripts.feature_experiments` (needed to unpickle `best_model.joblib`) resolve on `sys.path`.

### 1. Environment Variables

Copy `.env.example` to `.env` at the repository root:

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
- **Linux / macOS (Bash):**
  ```bash
  cp .env.example .env
  ```

Backend environment variables (defined in `backend/app/core/config.py`):
- `APP_ENV` — Runtime environment label (default: `development`)
- `DATABASE_URL` — SQLAlchemy connection string (`.env.example`: `sqlite:///./backend/maintena.db`; supports `postgresql+psycopg://...`)
- `ALLOWED_ORIGINS` — Comma-separated CORS origins (default: `http://localhost:5173,http://127.0.0.1:5173`)
- `ARTIFACTS_DIR` — Path to model artifacts (default: `backend/artifacts`)
- `RAW_DATA_PATH` — Path to UCI CSV (default: `ml/data/raw/ai4i2020.csv`)

Frontend environment variable (set in `frontend/.env.local` if overriding locally):
- `VITE_API_BASE_URL` — Backend base URL (defaults to `http://localhost:8000` in `frontend/src/api/config.js`)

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

#### Dependency Manifests (`backend/requirements.txt` vs. `ml/requirements-ml.txt`)

- **`backend/requirements.txt`** contains everything needed to run and test the FastAPI API in production: FastAPI, Uvicorn, Pydantic/Settings, SQLAlchemy + `psycopg[binary]`, exact pinned ML inference packages (`scikit-learn==1.6.1`, `pandas==2.3.3`, `numpy==2.2.6`, `joblib==1.6.0`), `matplotlib`, `seaborn`, and `requests` (required when `joblib.load()` unpickles `ml.scripts.feature_experiments.DomainFeatureEngineer`), plus `pytest` and `httpx`.
- **`ml/requirements-ml.txt`** inherits `-r ../backend/requirements.txt` to keep ML library pins identical and adds `ucimlrepo>=0.0.7,<1.0.0` (alongside plotting/HTTP bounds) for dataset acquisition and offline ML experiment scripts (`pip install -r ml/requirements-ml.txt`).

### 3. Initialize the Database (Required Before Database Endpoints)

The application does **not** automatically recreate or seed tables on FastAPI startup. Initialize the SQLite/PostgreSQL tables and idempotent machine seed data explicitly before starting or querying database-dependent endpoints (`/api/machines`, `/api/predictions`, `/api/analytics/*`, `POST /api/predict`):

```bash
python -m backend.app.db.init_db
```

*(Pass `--no-seed` to create tables without inserting the 6 sample `L`/`M`/`H` machines.)*

### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 5. Start Backend & Frontend (Separate Terminals)

- **Terminal 1 — Backend (from repository root with `.venv` activated):**
  ```bash
  uvicorn backend.app.main:app --reload --port 8000
  ```
- **Terminal 2 — Frontend (from `frontend/`):**
  ```bash
  cd frontend
  npm run dev
  ```
  Open the local Vite URL printed in the terminal (default: `http://localhost:5173`).

---

## Testing & Verification

### Verified Automated Results

- **Backend test suite (`backend/tests`):** `39` passed (`test_predict_api.py`, `test_database.py`, `test_api_persistence.py`, `test_analytics_api.py`)
- **ML pipeline test suite (`ml/tests`):** `17` passed (`test_data_preparation.py`, `test_train_models.py`, `test_feature_experiments.py`, `test_threshold_tuning.py`, `test_finalize_model.py`)
- **Combined Pytest run:** **`56` passed**
- **Frontend production build (`npm run build`):** **Passed** (`dist/` generated)
- **Frontend unit tests:** **No automated frontend unit-test suite is currently configured** in `frontend/package.json` (`dev`, `build`, and `preview` scripts only).

### Run Commands

Run from the repository root with `.venv` activated:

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

## Deployment Architecture (Render + Vercel)

### Backend on Render (`https://maintenaai-backend.onrender.com`)

- **Root Directory:** `.` *(repository root, required so `backend/artifacts/best_model.joblib` can import `ml.scripts.feature_experiments`)*
- **Build Command:** `pip install -r backend/requirements.txt`
- **Database Initialization:** Run `python -m backend.app.db.init_db` in Render's Pre-Deploy Command (or once via Render Shell for a managed PostgreSQL database). Note that SQLite storage on Render's free tier is ephemeral across restarts/redeploys; attach a Render PostgreSQL database via `DATABASE_URL` for persistent production history.
- **Start Command:** `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`
- **Required Environment Variables:**
  - `APP_ENV=production`
  - `DATABASE_URL` (PostgreSQL connection URL if using managed Postgres; `postgres://` and `postgresql://` are automatically normalized to `postgresql+psycopg://`)
  - `ALLOWED_ORIGINS` (`https://maintena-ai.vercel.app`)

### Frontend on Vercel (`https://maintena-ai.vercel.app`)

- **Root Directory:** `frontend`
- **Framework Preset:** Vite
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **SPA Routing:** Configured via `frontend/vercel.json` to rewrite routes (`/`, `/predict`, `/machines`, `/history`) to `/index.html`.
- **Required Environment Variable:**
  - `VITE_API_BASE_URL` (`https://maintenaai-backend.onrender.com`, without a trailing slash)
