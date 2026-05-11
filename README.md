# 📉 Customer Churn Prediction — End-to-End ML Pipeline

> **Production-ready machine learning system** demonstrating the full MLOps lifecycle:
> data ingestion → feature engineering → model training → experiment tracking → REST API → containerisation → deployment.

[![CI/CD](https://github.com/YOUR_USERNAME/ml-churn-predictor/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/YOUR_USERNAME/ml-churn-predictor/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.13-0194E2.svg)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED.svg)](https://www.docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🌐 Live Demo

| Service | URL |
|---|---|
| **Streamlit App** | https://ml-churn-frontend.onrender.com |
| **FastAPI Docs** | https://ml-churn-api.onrender.com/docs |
| **MLflow UI** | Run locally (see below) |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User / Recruiter                         │
└───────────────────────────┬─────────────────────────────────────┘
                            │ Browser
                    ┌───────▼────────┐
                    │  Streamlit UI  │  :8501
                    └───────┬────────┘
                            │ HTTP POST /api/v1/predict
                    ┌───────▼────────┐
                    │   FastAPI API  │  :8000
                    │  (Pydantic +   │
                    │   Exception    │
                    │   handling)    │
                    └───────┬────────┘
                            │
              ┌─────────────┼──────────────┐
              │             │              │
     ┌────────▼──────┐  ┌───▼──────┐  ┌───▼──────────┐
     │  Preprocessor │  │   Model  │  │  MLflow UI   │
     │  (joblib)     │  │  (joblib)│  │  :5000       │
     └───────────────┘  └──────────┘  └──────────────┘
```

---

## ✨ Features

### ML Pipeline
- **4 candidate models**: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
- **Stratified train/val/test split** with class-balanced training
- **Model selection** by validation ROC-AUC
- **Automatic preprocessor persistence** via joblib

### Experiment Tracking (MLflow)
- Parameters, metrics, and artifacts logged per run
- Visual experiment comparison in MLflow UI
- Model versioning and artifact storage

### REST API (FastAPI)
- `GET  /api/v1/health` — liveness + readiness probe
- `POST /api/v1/predict` — single-record churn prediction
- `POST /api/v1/train` — background training trigger
- Full **Pydantic validation** with descriptive errors
- Swagger UI at `/docs`, ReDoc at `/redoc`

### Production Hardening
- Structured logging with **Loguru** (console + rotating file)
- Custom exception hierarchy for fine-grained error handling
- **Non-root Docker user**, multi-stage build, health checks
- **GitHub Actions** CI/CD with lint → test → build → deploy

---

## 📁 Project Structure

```
ml-churn-predictor/
├── app/
│   ├── api/
│   │   ├── routes.py          # FastAPI route handlers
│   │   └── schemas.py         # Pydantic request/response models
│   ├── core/
│   │   ├── config.py          # Environment-based configuration
│   │   ├── data_pipeline.py   # Ingestion, preprocessing, splitting
│   │   ├── exceptions.py      # Custom exception hierarchy
│   │   ├── logging.py         # Loguru setup
│   │   ├── run_training.py    # Training entrypoint script
│   │   └── trainer.py         # Model training + MLflow tracking
│   ├── models/
│   │   ├── predictor.py       # ModelService singleton + inference
│   │   └── saved/             # Persisted model + preprocessor
│   └── main.py                # FastAPI app factory + lifespan
├── data/
│   ├── raw/                   # Raw CSV data (gitignored)
│   └── processed/             # Transformed data (gitignored)
├── docker/
│   ├── Dockerfile.api         # Multi-stage API image
│   ├── Dockerfile.streamlit   # Frontend image
│   └── docker-compose.yml     # Full stack orchestration
├── tests/
│   ├── test_api.py            # API integration tests
│   └── test_data_pipeline.py  # Data pipeline unit tests
├── .github/
│   └── workflows/
│       └── ci-cd.yml          # GitHub Actions pipeline
├── streamlit_app.py           # Streamlit frontend
├── render.yaml                # Render.com deployment config
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### Option 1: Docker Compose (Recommended)

```bash
git clone https://github.com/YOUR_USERNAME/ml-churn-predictor.git
cd ml-churn-predictor

# Start all services (MLflow + API + Frontend)
docker compose -f docker/docker-compose.yml up --build

# Services:
#   Streamlit  → http://localhost:8501
#   API Docs   → http://localhost:8000/docs
#   MLflow UI  → http://localhost:5000
```

### Option 2: Local Development

```bash
# 1. Clone and set up environment
git clone https://github.com/YOUR_USERNAME/ml-churn-predictor.git
cd ml-churn-predictor
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Copy environment config
cp .env.example .env

# 3. Train the model
python -m app.core.run_training --no-mlflow

# 4. Start the API (in terminal 1)
uvicorn app.main:app --reload --port 8000

# 5. Start the frontend (in terminal 2)
streamlit run streamlit_app.py

# 6. (Optional) Start MLflow tracking server (in terminal 3)
mlflow server --host 0.0.0.0 --port 5000
```

---

## 🔌 API Reference

### POST `/api/v1/predict`

**Request body:**
```json
{
  "tenure": 12,
  "monthly_charges": 65.50,
  "total_charges": 786.0,
  "num_products": 2,
  "support_tickets": 3,
  "avg_session_duration_mins": 18.5,
  "contract_type": "Month-to-month",
  "internet_service": "Fiber optic",
  "payment_method": "Electronic check"
}
```

**Response:**
```json
{
  "prediction": 1,
  "churn_label": "Will Churn",
  "churn_probability": 0.7842,
  "confidence": "High",
  "model_version": "1.0.0"
}
```

**cURL example:**
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 12, "monthly_charges": 65.5, "total_charges": 786.0,
    "num_products": 2, "support_tickets": 3,
    "avg_session_duration_mins": 18.5,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check"
  }'
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=app --cov-report=html

# Run only API tests
pytest tests/test_api.py -v
```

---

## ☁️ Deployment

### Render (Free Tier)
```bash
# render.yaml is already configured
# Just connect your GitHub repo to Render and it auto-deploys
```

### Manual Docker
```bash
# Build API image
docker build -f docker/Dockerfile.api -t ml-churn-api .

# Run
docker run -p 8000:8000 ml-churn-api
```

---

## 📊 Model Performance

| Model | Val ROC-AUC | Test ROC-AUC | Test F1 | Train Time |
|---|---|---|---|---|
| XGBoost | ~0.88 | ~0.87 | ~0.72 | ~3s |
| Random Forest | ~0.86 | ~0.85 | ~0.70 | ~4s |
| Gradient Boosting | ~0.85 | ~0.84 | ~0.68 | ~8s |
| Logistic Regression | ~0.78 | ~0.77 | ~0.62 | <1s |

*Results on synthetic data. Replace with real dataset for production metrics.*

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| ML | Scikit-learn, XGBoost, LightGBM |
| API | FastAPI, Pydantic, Uvicorn |
| Tracking | MLflow |
| Frontend | Streamlit |
| Logging | Loguru |
| Containers | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Deploy | Render / Railway |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

```bash
# Format code
ruff format app/ tests/

# Lint
ruff check app/ tests/
```

---

## 📄 License

MIT © 2025 — Built as a portfolio project by a UQ Data Science MSc graduate.
