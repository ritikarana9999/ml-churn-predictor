"""
FastAPI application factory with lifespan model loading.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.core.config import APP_NAME, MODEL_VERSION, APP_ENV
from app.core.logging import logger
from app.core.exceptions import ModelNotFoundError
from app.models.predictor import _service as model_service
from app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup; clean up on shutdown."""
    logger.info(f"Starting {APP_NAME} | env={APP_ENV}")
    try:
        model_service.load()
        logger.info("Model service ready")
    except ModelNotFoundError:
        logger.warning(
            "Model not found — API will start in degraded mode. "
            "POST /train to train a model."
        )
    yield
    logger.info(f"Shutting down {APP_NAME}")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Customer Churn Prediction API",
        description=(
            "End-to-end ML pipeline exposing churn predictions via REST API. "
            "Trained with XGBoost, Random Forest, and Logistic Regression. "
            "Experiments tracked with MLflow."
        ),
        version=MODEL_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router, prefix="/api/v1")

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/docs")

    return app


app = create_app()
