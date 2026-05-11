"""
Training entrypoint — run this to train and save the model.

Usage:
    python -m app.core.run_training
    python -m app.core.run_training --samples 10000
"""
import argparse
import sys
from app.core.data_pipeline import load_data, preprocess_data, get_train_val_test_split
from app.core.trainer import train_models
from app.core.logging import logger


def run(n_samples: int = 5000, use_mlflow: bool = True) -> None:
    logger.info("=" * 60)
    logger.info("ML PIPELINE — Training run started")
    logger.info("=" * 60)

    # 1. Ingest
    df = load_data()
    logger.info(f"Dataset shape: {df.shape}")

    # 2. Preprocess
    X, y, preprocessor = preprocess_data(df, fit=True)

    # 3. Split
    X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(X, y)

    # 4. Train + track
    results = train_models(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        use_mlflow=use_mlflow,
    )

    # 5. Report
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"  Best model    : {results['best_model_name']}")
    logger.info(f"  Test ROC-AUC  : {results['best_metrics']['roc_auc']}")
    logger.info(f"  Test F1       : {results['best_metrics']['f1']}")
    logger.info(f"  Test Accuracy : {results['best_metrics']['accuracy']}")
    logger.info(f"  Test Precision: {results['best_metrics']['precision']}")
    logger.info(f"  Test Recall   : {results['best_metrics']['recall']}")
    logger.info("=" * 60)

    logger.info("All model results:")
    for name, res in results["all_results"].items():
        logger.info(
            f"  {name:30s} | val_auc={res['val_metrics']['roc_auc']} "
            f"| test_auc={res['test_metrics']['roc_auc']} "
            f"| {res['training_time_secs']}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ML training pipeline")
    parser.add_argument("--samples", type=int, default=5000, help="Synthetic sample count")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    args = parser.parse_args()
    run(n_samples=args.samples, use_mlflow=not args.no_mlflow)
