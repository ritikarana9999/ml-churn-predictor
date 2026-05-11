"""
FastAPI route definitions.

Endpoints:
  GET  /health    — liveness + readiness probe
  POST /predict   — single-record churn prediction
  POST /train     — trigger a full training run (admin use)
"""
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, status

from app.api.schemas import (
    PredictRequest, PredictResponse, HealthResponse, TrainResponse,
)
from app.models.predictor import ModelService, get_model_service
from app.core.logging import logger
from app.core.exceptions import (
    ModelNotFoundError, ModelLoadError, PredictionError, DataIngestionError,
)
from app.core.config import APP_NAME, MODEL_VERSION

router = APIRouter()


# ── /health ────────────────────────────────────────────────────────────────────
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health_check(svc: ModelService = Depends(get_model_service)) -> HealthResponse:
    """Liveness and readiness probe. Returns model load status."""
    return HealthResponse(
        status="ok" if svc.is_ready else "degraded",
        model_loaded=svc.is_ready,
        model_version=MODEL_VERSION,
        service=APP_NAME,
    )


# ── /predict ───────────────────────────────────────────────────────────────────
@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict customer churn",
    tags=["Prediction"],
    status_code=status.HTTP_200_OK,
)
async def predict(
    payload: PredictRequest,
    svc: ModelService = Depends(get_model_service),
) -> PredictResponse:
    """
    Accepts a customer feature vector and returns a churn prediction.

    - **prediction**: 0 (no churn) or 1 (churn)
    - **churn_probability**: model confidence score (0.0–1.0)
    - **confidence**: High / Medium / Low band
    """
    if not svc.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Run /train first or check server logs.",
        )

    try:
        features = payload.model_dump()
        # Convert enum values to strings for the preprocessor
        features["contract_type"] = features["contract_type"].value if hasattr(features["contract_type"], "value") else features["contract_type"]
        features["internet_service"] = features["internet_service"].value if hasattr(features["internet_service"], "value") else features["internet_service"]
        features["payment_method"] = features["payment_method"].value if hasattr(features["payment_method"], "value") else features["payment_method"]

        result = svc.predict(features)
        result["churn_label"] = "Will Churn" if result["prediction"] == 1 else "Will Not Churn"

        logger.info(
            f"Prediction | churn={result['prediction']} "
            f"| prob={result['churn_probability']} "
            f"| tenure={payload.tenure}mo"
        )
        return PredictResponse(**result)

    except PredictionError as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(f"Unexpected error during prediction: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred. Check server logs.",
        )


# ── /train ─────────────────────────────────────────────────────────────────────
@router.post(
    "/train",
    response_model=TrainResponse,
    summary="Trigger model training",
    tags=["Admin"],
    status_code=status.HTTP_202_ACCEPTED,
)
async def trigger_training(
    background_tasks: BackgroundTasks,
    svc: ModelService = Depends(get_model_service),
) -> TrainResponse:
    """
    Triggers a full training run in the background.
    On completion, the newly trained model is loaded automatically.

    Note: In production, protect this endpoint with authentication.
    """
    def _run_training():
        try:
            from app.core.data_pipeline import load_data, preprocess_data, get_train_val_test_split
            from app.core.trainer import train_models

            logger.info("Background training job started")
            df = load_data()
            X, y, preprocessor = preprocess_data(df, fit=True)
            X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(X, y)
            results = train_models(X_train, y_train, X_val, y_val, X_test, y_test, use_mlflow=False)
            svc.load()
            logger.info(f"Background training complete | best={results['best_model_name']}")
        except Exception as exc:
            logger.error(f"Background training failed: {exc}")

    background_tasks.add_task(_run_training)

    return TrainResponse(
        status="accepted",
        best_model="training_in_progress",
        test_roc_auc=0.0,
        test_f1=0.0,
        message="Training job queued. The model will reload automatically on completion.",
    )
