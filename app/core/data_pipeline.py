"""
Data pipeline — ingestion, synthetic data generation, and preprocessing.

For production: replace `generate_synthetic_data()` with your real data source
(S3, database query, API call, etc.).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import joblib

from app.core.config import RAW_DATA_PATH, PROCESSED_DATA_PATH, PREPROCESSOR_PATH
from app.core.logging import logger
from app.core.exceptions import DataIngestionError, PreprocessingError


# ── Feature schema ─────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_products", "support_tickets", "avg_session_duration_mins",
]

CATEGORICAL_FEATURES = [
    "contract_type", "internet_service", "payment_method",
]

TARGET = "churned"

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ── Synthetic data generation ──────────────────────────────────────────────────
def generate_synthetic_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic customer churn dataset.
    Replace this with your actual data source in production.
    """
    rng = np.random.default_rng(seed)
    logger.info(f"Generating synthetic churn dataset | n_samples={n_samples}")

    tenure = rng.integers(1, 73, n_samples)
    monthly_charges = rng.uniform(20, 120, n_samples).round(2)
    total_charges = (tenure * monthly_charges + rng.normal(0, 50, n_samples)).clip(0).round(2)
    num_products = rng.integers(1, 6, n_samples)
    support_tickets = rng.poisson(lam=1.5, size=n_samples)
    avg_session_duration = rng.exponential(scale=25, size=n_samples).round(1)

    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.25, 0.20],
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"],
        size=n_samples,
        p=[0.35, 0.45, 0.20],
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_samples,
        p=[0.35, 0.20, 0.25, 0.20],
    )

    # Churn probability influenced by real-world signals
    churn_prob = (
        0.05
        + 0.3 * (contract_type == "Month-to-month")
        - 0.15 * (tenure > 36)
        + 0.1 * (monthly_charges > 80)
        + 0.05 * (support_tickets > 2)
        + rng.uniform(-0.05, 0.05, n_samples)
    ).clip(0, 1)
    churned = (rng.uniform(0, 1, n_samples) < churn_prob).astype(int)

    df = pd.DataFrame({
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_products": num_products,
        "support_tickets": support_tickets,
        "avg_session_duration_mins": avg_session_duration,
        "contract_type": contract_type,
        "internet_service": internet_service,
        "payment_method": payment_method,
        "churned": churned,
    })

    logger.info(f"Dataset generated | churn_rate={churned.mean():.2%}")
    return df


# ── Ingestion ──────────────────────────────────────────────────────────────────
def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load raw data from disk or generate synthetic data if unavailable."""
    data_path = path or RAW_DATA_PATH
    try:
        if data_path.exists():
            logger.info(f"Loading data from {data_path}")
            df = pd.read_csv(data_path)
        else:
            logger.warning(f"Data file not found at {data_path} — generating synthetic data")
            df = generate_synthetic_data()
            data_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(data_path, index=False)
            logger.info(f"Synthetic data saved to {data_path}")
        return df
    except Exception as exc:
        raise DataIngestionError(f"Failed to load data: {exc}") from exc


# ── Preprocessing ──────────────────────────────────────────────────────────────
def build_preprocessor() -> ColumnTransformer:
    """Construct the sklearn ColumnTransformer pipeline."""
    numeric_pipeline = Pipeline([("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def preprocess_data(
    df: pd.DataFrame,
    fit: bool = True,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[np.ndarray, np.ndarray, ColumnTransformer]:
    """
    Clean and transform raw data.

    Args:
        df:           Raw DataFrame.
        fit:          If True, fit a new preprocessor; else use provided one.
        preprocessor: Pre-fitted preprocessor for inference-time use.

    Returns:
        X (features array), y (target array), fitted preprocessor.
    """
    try:
        logger.info("Starting preprocessing")

        # Basic cleaning
        df = df.copy()
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
        df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES, inplace=True)

        X_raw = df[ALL_FEATURES]
        y = df[TARGET].values if TARGET in df.columns else None

        if fit:
            preprocessor = build_preprocessor()
            X = preprocessor.fit_transform(X_raw)
            logger.info(f"Preprocessor fitted | X shape={X.shape}")
            # Persist preprocessor
            PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(preprocessor, PREPROCESSOR_PATH)
            logger.info(f"Preprocessor saved to {PREPROCESSOR_PATH}")
        else:
            if preprocessor is None:
                raise PreprocessingError("Preprocessor must be provided when fit=False")
            X = preprocessor.transform(X_raw)

        return X, y, preprocessor

    except PreprocessingError:
        raise
    except Exception as exc:
        raise PreprocessingError(f"Preprocessing failed: {exc}") from exc


def get_train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple:
    """Stratified three-way split."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=seed
    )
    logger.info(
        f"Split | train={len(X_train)} | val={len(X_val)} | test={len(X_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
