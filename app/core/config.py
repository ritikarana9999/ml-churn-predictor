"""
Application configuration — loads from environment variables with sensible defaults.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "app" / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── App ────────────────────────────────────────────────────────────────────────
APP_NAME: str = os.getenv("APP_NAME", "ml-churn-predictor")
APP_ENV: str = os.getenv("APP_ENV", "development")
APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT: int = int(os.getenv("APP_PORT", 8000))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

# ── MLflow ─────────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "churn-prediction")

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
MODEL_VERSION: str = os.getenv("MODEL_VERSION", "1.0.0")

# ── Data ───────────────────────────────────────────────────────────────────────
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "churn_data.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "processed"

# ── API ────────────────────────────────────────────────────────────────────────
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000")
STREAMLIT_PORT: int = int(os.getenv("STREAMLIT_PORT", 8501))
