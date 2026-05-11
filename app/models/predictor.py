"""
ModelService — loads persisted model + preprocessor and serves predictions.

Designed as a singleton loaded at API startup to avoid repeated disk I/O.
"""
import numpy as np
import pandas as pd
import joblib
from functools import lru_cache

from app.core.config import MODEL_PATH, PREPROCESSOR_PATH, MODEL_VERSION
from app.core.logging import logger
from app.core.exceptions import ModelNotFoundError, ModelLoadError, PredictionError
from app.core.data_pipeline import ALL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES


class ModelService:
    """Wraps a fitted sklearn model and preprocessor for inference."""

    def __init__(self) -> None:
        self.model = None
        self.preprocessor = None
        self.version = MODEL_VERSION
        self._loaded = False

    def load(self) -> None:
        """Load model and preprocessor from disk. Called once at startup."""
        try:
            if not MODEL_PATH.exists():
                raise ModelNotFoundError(
                    f"Model not found at {MODEL_PATH}. "
                    "Run the training pipeline first: python -m app.core.run_training"
                )
            if not PREPROCESSOR_PATH.exists():
                raise ModelNotFoundError(
                    f"Preprocessor not found at {PREPROCESSOR_PATH}. "
                    "Run the training pipeline first."
                )

            self.model = joblib.load(MODEL_PATH)
            self.preprocessor = joblib.load(PREPROCESSOR_PATH)
            self._loaded = True
            logger.info(
                f"Model loaded | version={self.version} | "
                f"type={type(self.model).__name__}"
            )

        except ModelNotFoundError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to deserialise model: {exc}") from exc

    def predict(self, features: dict) -> dict:
        """
        Run inference on a single customer record.

        Args:
            features: dict matching the feature schema in data_pipeline.py

        Returns:
            dict with prediction (0/1), probability, and confidence label.
        """
        if not self._loaded:
            raise ModelLoadError("Model has not been loaded. Call `.load()` first.")

        try:
            df = pd.DataFrame([features])

            # Ensure correct column order and types
            for col in NUMERIC_FEATURES:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            for col in CATEGORICAL_FEATURES:
                df[col] = df[col].astype(str)

            X = self.preprocessor.transform(df[ALL_FEATURES])
            prediction = int(self.model.predict(X)[0])
            probability = float(self.model.predict_proba(X)[0][1])

            confidence = (
                "High" if probability > 0.75 or probability < 0.25
                else "Medium" if probability > 0.60 or probability < 0.40
                else "Low"
            )

            return {
                "prediction": prediction,
                "churn_probability": round(probability, 4),
                "confidence": confidence,
                "model_version": self.version,
            }

        except Exception as exc:
            raise PredictionError(f"Inference failed: {exc}") from exc

    @property
    def is_ready(self) -> bool:
        return self._loaded


# ── Module-level singleton ─────────────────────────────────────────────────────
_service = ModelService()


def get_model_service() -> ModelService:
    """FastAPI dependency — returns the shared ModelService instance."""
    return _service
