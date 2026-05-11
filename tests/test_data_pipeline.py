"""
Unit tests for the data pipeline.
"""
import numpy as np
import pandas as pd
import pytest

from app.core.data_pipeline import (
    generate_synthetic_data,
    build_preprocessor,
    preprocess_data,
    get_train_val_test_split,
    ALL_FEATURES, TARGET,
)


class TestDataGeneration:
    def test_generates_correct_shape(self):
        df = generate_synthetic_data(n_samples=500)
        assert len(df) == 500

    def test_has_all_required_columns(self):
        df = generate_synthetic_data(n_samples=100)
        assert all(col in df.columns for col in ALL_FEATURES + [TARGET])

    def test_target_is_binary(self):
        df = generate_synthetic_data(n_samples=200)
        assert set(df[TARGET].unique()).issubset({0, 1})

    def test_churn_rate_reasonable(self):
        df = generate_synthetic_data(n_samples=2000, seed=0)
        churn_rate = df[TARGET].mean()
        assert 0.05 <= churn_rate <= 0.60, f"Unrealistic churn rate: {churn_rate:.2%}"

    def test_reproducible_with_same_seed(self):
        df1 = generate_synthetic_data(n_samples=100, seed=99)
        df2 = generate_synthetic_data(n_samples=100, seed=99)
        pd.testing.assert_frame_equal(df1, df2)


class TestPreprocessing:
    @pytest.fixture
    def sample_df(self):
        return generate_synthetic_data(n_samples=300)

    def test_preprocess_returns_correct_types(self, sample_df):
        X, y, preprocessor = preprocess_data(sample_df, fit=True)
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)

    def test_preprocess_no_nan(self, sample_df):
        X, y, _ = preprocess_data(sample_df, fit=True)
        assert not np.isnan(X).any()

    def test_transform_single_row(self, sample_df):
        _, _, preprocessor = preprocess_data(sample_df, fit=True)
        single_row = sample_df.iloc[[0]]
        X_single, _, _ = preprocess_data(single_row, fit=False, preprocessor=preprocessor)
        assert X_single.shape[0] == 1

    def test_split_proportions(self, sample_df):
        X, y, _ = preprocess_data(sample_df, fit=True)
        X_train, X_val, X_test, y_train, y_val, y_test = get_train_val_test_split(
            X, y, val_size=0.15, test_size=0.15
        )
        total = len(X_train) + len(X_val) + len(X_test)
        assert total == len(X)
        assert len(X_test) / total == pytest.approx(0.15, abs=0.02)
