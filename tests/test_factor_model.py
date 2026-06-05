"""Tests for factor risk model."""

import numpy as np
import pandas as pd
import pytest

from src.factor_model import (
    estimate_factor_loadings,
    factor_covariance,
    build_covariance_matrix,
    ledoit_wolf_shrinkage,
    ewma_covariance,
    FactorRiskModel,
)
from src.data import generate_synthetic_returns, generate_factor_returns


@pytest.fixture
def sample_data():
    returns = generate_synthetic_returns(n_assets=10, n_periods=500, seed=123)
    factors = generate_factor_returns(n_periods=500, seed=123)
    return returns, factors


class TestFactorLoadings:
    def test_correct_shape(self, sample_data):
        returns, factors = sample_data
        loadings, residuals = estimate_factor_loadings(returns, factors)
        assert loadings.shape == (10, 4)
        assert residuals.shape == (500, 10)

    def test_residuals_near_zero_mean(self, sample_data):
        returns, factors = sample_data
        _, residuals = estimate_factor_loadings(returns, factors)
        # Residual means should be close to zero (OLS property)
        assert np.all(np.abs(residuals.mean(axis=0)) < 0.01)


class TestCovarianceEstimation:
    def test_factor_cov_positive_semidefinite(self, sample_data):
        _, factors = sample_data
        cov = factor_covariance(factors)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_ledoit_wolf_positive_definite(self, sample_data):
        returns, _ = sample_data
        cov = ledoit_wolf_shrinkage(returns)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues > 0)

    def test_ewma_positive_semidefinite(self, sample_data):
        returns, _ = sample_data
        cov = ewma_covariance(returns, halflife=60)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_ledoit_wolf_symmetric(self, sample_data):
        returns, _ = sample_data
        cov = ledoit_wolf_shrinkage(returns)
        assert np.allclose(cov, cov.T, atol=1e-10)


class TestFactorRiskModel:
    def test_covariance_is_symmetric(self, sample_data):
        returns, factors = sample_data
        model = FactorRiskModel(returns, factors, cov_method="factor")
        assert np.allclose(model.covariance, model.covariance.T, atol=1e-10)

    def test_systematic_plus_idiosyncratic(self, sample_data):
        returns, factors = sample_data
        model = FactorRiskModel(returns, factors, cov_method="factor")
        total = model.systematic_risk() + model.idiosyncratic_risk()
        assert np.allclose(model.covariance, total, atol=1e-10)

    def test_asset_risk_positive(self, sample_data):
        returns, factors = sample_data
        model = FactorRiskModel(returns, factors, cov_method="shrinkage")
        risk = model.asset_risk()
        assert np.all(risk > 0)
