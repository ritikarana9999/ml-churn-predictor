"""
Model training pipeline with MLflow experiment tracking.

Trains multiple classifiers, compares them, saves the best model,
and logs everything to MLflow for reproducibility and auditability.
"""
import time
import joblib
import numpy as np
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, classification_report,
)
from xgboost import XGBClassifier

from app.core.config import (
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MODEL_PATH,
)
from app.core.logging import logger
from app.core.exceptions import ModelTrainingError, MLflowError


# ── Candidate models ───────────────────────────────────────────────────────────
CANDIDATE_MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced",
        n_jobs=-1, random_state=42,
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42,
    ),
    "xgboost": XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5,
        scale_pos_weight=3, use_label_encoder=False,
        eval_metric="logloss", random_state=42, verbosity=0,
    ),
}


# ── Metrics helper ─────────────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
    }


# ── MLflow setup ───────────────────────────────────────────────────────────────
def _setup_mlflow() -> None:
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        logger.info(f"MLflow tracking URI: {MLFLOW_TRACKING_URI}")
    except Exception as exc:
        logger.warning(f"MLflow setup failed (continuing without tracking): {exc}")


# ── Training loop ──────────────────────────────────────────────────────────────
def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    use_mlflow: bool = True,
) -> dict:
    """
    Train all candidate models, track experiments, and return results.

    Returns:
        dict with keys: best_model_name, best_model, best_metrics, all_results
    """
    _setup_mlflow()

    all_results = {}
    best_auc = -1.0
    best_model = None
    best_model_name = ""

    for name, model in CANDIDATE_MODELS.items():
        logger.info(f"Training {name}...")
        start = time.time()

        try:
            run_name = f"{name}-{int(time.time())}"

            # Context manager falls back gracefully if MLflow is unreachable
            ctx = mlflow.start_run(run_name=run_name) if use_mlflow else _null_context()

            with ctx:
                # ── Train ──────────────────────────────────────────────────────
                model.fit(X_train, y_train)
                elapsed = round(time.time() - start, 2)

                # ── Val metrics ────────────────────────────────────────────────
                y_val_pred = model.predict(X_val)
                y_val_prob = model.predict_proba(X_val)[:, 1]
                val_metrics = compute_metrics(y_val, y_val_pred, y_val_prob)

                # ── Test metrics ───────────────────────────────────────────────
                y_test_pred = model.predict(X_test)
                y_test_prob = model.predict_proba(X_test)[:, 1]
                test_metrics = compute_metrics(y_test, y_test_pred, y_test_prob)

                # ── MLflow logging ─────────────────────────────────────────────
                if use_mlflow and mlflow.active_run():
                    mlflow.log_param("model_name", name)
                    mlflow.log_param("training_samples", len(X_train))
                    mlflow.log_metric("val_roc_auc", val_metrics["roc_auc"])
                    mlflow.log_metric("val_f1", val_metrics["f1"])
                    mlflow.log_metric("val_accuracy", val_metrics["accuracy"])
                    mlflow.log_metric("test_roc_auc", test_metrics["roc_auc"])
                    mlflow.log_metric("test_f1", test_metrics["f1"])
                    mlflow.log_metric("training_time_secs", elapsed)
                    mlflow.sklearn.log_model(model, artifact_path=name)

                all_results[name] = {
                    "model": model,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "training_time_secs": elapsed,
                }

                logger.info(
                    f"{name} | val_auc={val_metrics['roc_auc']} "
                    f"| test_auc={test_metrics['roc_auc']} | {elapsed}s"
                )

                # Track best by val ROC-AUC
                if val_metrics["roc_auc"] > best_auc:
                    best_auc = val_metrics["roc_auc"]
                    best_model = model
                    best_model_name = name

        except Exception as exc:
            logger.error(f"Training failed for {name}: {exc}")
            raise ModelTrainingError(f"Training failed for {name}: {exc}") from exc

    # ── Save best model ────────────────────────────────────────────────────────
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    logger.info(
        f"Best model: {best_model_name} | val_auc={best_auc} | saved to {MODEL_PATH}"
    )

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_metrics": all_results[best_model_name]["test_metrics"],
        "all_results": all_results,
    }


# ── Null context manager (when MLflow is skipped) ──────────────────────────────
from contextlib import contextmanager

@contextmanager
def _null_context():
    yield None
