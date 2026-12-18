# MaintenaAI — AI-Powered Predictive Maintenance System

An end-to-end predictive maintenance web application built on the **UCI AI4I 2020 Predictive Maintenance Dataset** (`10,000` records, `3.39%` failure rate). MaintenaAI trains and compares four binary classification models, selects the final pipeline using validation F2-score, serves real-time failure probability predictions via **FastAPI**, persists prediction history in **SQLite/PostgreSQL (SQLAlchemy)**, and visualizes fleet analytics in **React + Vite + Tailwind CSS v4 + Recharts**.

---

## Implemented Features

1. **Dashboard (`/`)** — Database-derived KPI cards (`Total Machines`, `Total Predictions`, `Predicted Failures`, `Predicted Healthy`, `Overall Failure Rate`), stacked daily prediction trends (`7D` / `14D` / `30D`), per-machine breakdown, and latest prediction activity.
2. **New Prediction (`/predict`)** — Validated 6-sensor input form with optional registered machine linking, failure probability vs. decision threshold comparison, derived pipeline features, backend interpretation, and automatic history persistence.
3. **Machines (`/machines`)** — Registered industrial asset inventory (`L`, `M`, `H`) with type filtering, per-machine historical prediction analytics, and individual machine detail views.
4. **Prediction History (`/history`)** — Paginated, newest-first audit log of persisted predictions with machine and outcome filtering plus individual record inspection.

*(Note: ML model comparison plots and evaluation reports are generated in `ml/reports/`. Dedicated in-app pages for offline ML experiment comparison, raw 10,000-row UCI CSV browsing, and authentication are potential future extensions rather than currently implemented UI routes.)*

---

## ML Workflow & Final Selected Model

- **Dataset:** Official UCI AI4I 2020 (`ml/data/raw/ai4i2020.csv`, `10,000 × 14`, target `Machine failure`).
- **Leakage Prevention & Splitting:** Identifiers (`UID`, `Product ID`) and failure-mode diagnosis columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded. Data is split once with `random_state = 42` into **60% train (`6,000`) / 20% validation (`2,000`) / 20% untouched test (`2,000`)**.
- **Models Compared:** Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting across:
  - **6 original features** (`Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`) vs. **6 original + 2 engineered features** (`temp_diff_k`, `power_proxy_w`).
  - Unweighted vs. balanced sample-weighted training (`compute_sample_weight("balanced", y_train)`).
  - Validation-only probability threshold tuning optimizing **F2-score**.
- **Final Selected Model (`backend/artifacts/best_model.joblib`):**
  - **Classifier:** Unweighted `RandomForestClassifier(n_estimators=100, random_state=42)` with the 8-feature preprocessing `Pipeline` (`DomainFeatureEngineer` → `ColumnTransformer` → classifier).
  - **Decision Threshold:** `0.2900` (selected on validation F2-score).
  - **Validation Metrics (`n = 2,000`):** Accuracy `0.9885`, Precision `0.8689`, Recall `0.7794`, F1 `0.8217`, F2 `0.7958`, ROC-AUC `0.9622`, PR-AUC `0.8468` (`TP=53, FN=15, FP=8, TN=1924`).
  - **Untouched Test Metrics (`n = 2,000`):** Accuracy `0.9890`, Precision `0.8485`, Recall `0.8235`, F1 `0.8358`, F2 `0.8284`, ROC-AUC `0.9638`, PR-AUC `0.8656` (`TP=56, FN=12, FP=10, TN=1922`).

---

## Tech Stack & Monorepo Architecture

- **ML:** Python `3.12`, Scikit-learn `1.6.1`, Pandas `2.3.3`, NumPy `2.2.6`, Joblib `1.6.0`, Matplotlib, Seaborn
- **Backend:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy `2.x` (SQLite locally, PostgreSQL-compatible via `psycopg[binary]`)
- **Frontend:** React `19`, Vite `6`, Tailwind CSS v4 (`@tailwindcss/vite`), React Router v7, Recharts, Lucide React
- **Testing:** Pytest, FastAPI `TestClient` (`httpx`)

```text
MaintenaAI/
├── .env.example                 # Environment variable template
├── ml/                          # Dataset acquisition, EDA, training, tuning & reports
│   ├── requirements-ml.txt
│   ├── data/raw/ai4i2020.csv
│   ├── scripts/
│   └── tests/
├── backend/                     # FastAPI API, SQLAlchemy models, persistence & artifacts
│   ├── requirements.txt
│   ├── artifacts/               # best_model.joblib & model_metadata.json
│   ├── app/
│   └── tests/
└── frontend/                    # React + Vite + Tailwind CSS v4 SPA
    ├── vercel.json              # SPA route fallback for Vercel
    ├── package.json
    └── src/
```

---

## Prerequisites

- **Python:** `3.12+` (verified with `3.12.3`)
- **Node.js & npm:** Node `24+` (verified with `v24.6.0`) and npm `11+`

---

## Local Setup & Running the Application

Run Python commands from the **repository root** (`MaintenaAI/`) so both `backend` and `ml.scripts.feature_experiments` (needed to unpickle `best_model.joblib`) resolve on `sys.path`.

### 1. Environment Variables

Copy `.env.example` to `.env` at the repository root:

```powershell
Copy-Item .env.example .env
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

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ml\requirements-ml.txt
```

*(For backend runtime only without plotting/acquisition tools, use `pip install -r backend\requirements.txt`.)*

### 3. Initialize the Database (Required Before Database Endpoints)

The application does **not** automatically recreate or seed tables on FastAPI startup. Initialize the SQLite/PostgreSQL tables and idempotent machine seed data explicitly before starting or querying database-dependent endpoints (`/api/machines`, `/api/predictions`, `/api/analytics/*`, `POST /api/predict`):

```powershell
python -m backend.app.db.init_db
```

*(Pass `--no-seed` to create tables without inserting the 6 sample `L`/`M`/`H` machines.)*

### 4. Install Frontend Dependencies

```powershell
cd frontend
npm install
cd ..
```

### 5. Start Backend & Frontend (Separate Terminals)

- **Terminal 1 — Backend (from repository root with `.venv` activated):**
  ```powershell
  uvicorn backend.app.main:app --reload --port 8000
  ```
- **Terminal 2 — Frontend (from `frontend/`):**
  ```powershell
  cd frontend
  npm run dev
  ```
  Open the local Vite URL printed in the terminal (default: `http://localhost:5173`).

---

## Testing & Verification Commands

Run from the repository root with `.venv` activated:

```powershell
# Backend API, persistence, database, and analytics tests
pytest backend\tests -v

# ML preparation, experiment, threshold, and artifact tests
pytest ml\tests -v

# Combined backend + ML test suite
pytest backend\tests ml\tests -v
```

Verify the frontend production build:

```powershell
cd frontend
npm run build
```

---

## Deployment Architecture (Render + Vercel)

### Backend on Render

- **Root Directory:** `.` *(repository root, required so `backend/artifacts/best_model.joblib` can import `ml.scripts.feature_experiments`)*
- **Build Command:** `pip install -r backend/requirements.txt`
- **Database Initialization:** Run `python -m backend.app.db.init_db` in Render's Pre-Deploy Command (or once via Render Shell for a managed PostgreSQL database). Note that SQLite storage on Render's free tier is ephemeral across restarts/redeploys; attach a Render PostgreSQL database via `DATABASE_URL` for persistent production history.
- **Start Command:** `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`
- **Required Environment Variables:**
  - `APP_ENV=production`
  - `DATABASE_URL` (PostgreSQL connection URL if using managed Postgres; `postgres://` and `postgresql://` are automatically normalized to `postgresql+psycopg://`)
  - `ALLOWED_ORIGINS` (set to your deployed Vercel frontend URL, e.g., `https://<your-vercel-app>.vercel.app`)

### Frontend on Vercel

- **Root Directory:** `frontend`
- **Framework Preset:** Vite
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **SPA Routing:** Configured via `frontend/vercel.json` to rewrite routes (`/`, `/predict`, `/machines`, `/history`) to `/index.html`.
- **Required Environment Variable:**
  - `VITE_API_BASE_URL` (set to your deployed Render backend URL, without a trailing slash)
