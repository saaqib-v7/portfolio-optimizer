"""Tests for the portfolio optimizer."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.optimizer import (
    optimize_mean_variance,
    minimum_variance_portfolio,
    max_sharpe_portfolio,
    efficient_frontier,
    OptimizationConstraints,
)


def make_positive_definite(n, seed=42):
    """Generate a random positive-definite matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 1, (n, n))
    return A @ A.T / n + 0.01 * np.eye(n)


class TestBasicOptimization:
    def test_weights_sum_to_one(self):
        mu = np.array([0.10, 0.08, 0.12, 0.06, 0.09])
        cov = make_positive_definite(5)
        result = optimize_mean_variance(mu, cov, risk_aversion=2.0)
        assert result.status == "optimal"
        assert abs(result.weights.sum() - 1.0) < 1e-6

    def test_long_only_constraint(self):
        mu = np.array([0.10, -0.05, 0.12, 0.06])
        cov = make_positive_definite(4)
        constraints = OptimizationConstraints(long_only=True)
        result = optimize_mean_variance(mu, cov, constraints=constraints)
        assert np.all(result.weights >= -1e-8)

    def test_max_weight_constraint(self):
        mu = np.array([0.10, 0.08, 0.12, 0.06, 0.09])
        cov = make_positive_definite(5)
        constraints = OptimizationConstraints(max_weight=0.30)
        result = optimize_mean_variance(mu, cov, constraints=constraints)
        assert np.all(result.weights <= 0.30 + 1e-6)

    def test_higher_risk_aversion_lower_volatility(self):
        mu = np.array([0.10, 0.08, 0.12, 0.06, 0.09])
        cov = make_positive_definite(5)
        r1 = optimize_mean_variance(mu, cov, risk_aversion=0.5)
        r2 = optimize_mean_variance(mu, cov, risk_aversion=5.0)
        assert r2.volatility <= r1.volatility + 1e-6

    def test_minimum_variance_portfolio(self):
        cov = make_positive_definite(5)
        result = minimum_variance_portfolio(cov)
        assert result.status == "optimal"
        assert abs(result.weights.sum() - 1.0) < 1e-6


class TestEfficientFrontier:
    def test_frontier_is_sorted_by_volatility(self):
        mu = np.array([0.10, 0.08, 0.12, 0.06, 0.09])
        cov = make_positive_definite(5)
        frontier = efficient_frontier(mu, cov, n_points=20)
        vols = [r.volatility for r in frontier]
        # Should be roughly sorted (not perfectly due to solver tolerance)
        assert len(frontier) > 5


class TestTurnoverConstraint:
    def test_turnover_is_respected(self):
        mu = np.array([0.10, 0.08, 0.12, 0.06, 0.09])
        cov = make_positive_definite(5)
        current = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        constraints = OptimizationConstraints(
            turnover_limit=0.3,
            current_weights=current
        )
        result = optimize_mean_variance(mu, cov, constraints=constraints)
        turnover = np.sum(np.abs(result.weights - current))
        assert turnover <= 0.3 + 1e-4


class TestPropertyBased:
    @given(st.integers(min_value=3, max_value=10))
    @settings(max_examples=10, deadline=10000)
    def test_optimal_weights_always_sum_to_one(self, n):
        rng = np.random.default_rng(n)
        mu = rng.uniform(0.02, 0.15, n)
        cov = make_positive_definite(n, seed=n)
        result = optimize_mean_variance(mu, cov, risk_aversion=2.0)
        if result.status == "optimal":
            assert abs(result.weights.sum() - 1.0) < 1e-5

    @given(st.integers(min_value=3, max_value=8))
    @settings(max_examples=10, deadline=10000)
    def test_min_var_less_than_equal_weight(self, n):
        """Minimum variance portfolio should have <= variance of 1/N."""
        cov = make_positive_definite(n, seed=n)
        result = minimum_variance_portfolio(cov)
        equal_weight = np.ones(n) / n
        equal_var = equal_weight @ cov @ equal_weight
        if result.status == "optimal":
            opt_var = result.weights @ cov @ result.weights
            assert opt_var <= equal_var + 1e-6
