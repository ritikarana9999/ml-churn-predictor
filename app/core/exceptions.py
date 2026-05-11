"""
Custom exception hierarchy for the ML pipeline.
Enables fine-grained error handling across API, model, and data layers.
"""


class MLPipelineError(Exception):
    """Base exception for all pipeline errors."""
    pass


class DataIngestionError(MLPipelineError):
    """Raised when data cannot be loaded or is malformed."""
    pass


class DataValidationError(MLPipelineError):
    """Raised when input data fails schema or value validation."""
    pass


class PreprocessingError(MLPipelineError):
    """Raised during feature engineering or transformation failures."""
    pass


class ModelNotFoundError(MLPipelineError):
    """Raised when a saved model file cannot be located."""
    pass


class ModelLoadError(MLPipelineError):
    """Raised when a model file exists but cannot be deserialised."""
    pass


class ModelTrainingError(MLPipelineError):
    """Raised when model training fails unexpectedly."""
    pass


class PredictionError(MLPipelineError):
    """Raised when inference fails at runtime."""
    pass


class MLflowError(MLPipelineError):
    """Raised for MLflow tracking or registry failures."""
    pass
