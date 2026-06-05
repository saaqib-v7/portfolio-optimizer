"""Tests for portfolio analytics."""

import numpy as np
import pandas as pd
import pytest

from src.analytics import (
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    maximum_drawdown,
    tracking_error,
    information_ratio,
    sortino_ratio,
)


@pytest.fixture
def sample_returns():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=500)
    returns = pd.Series(rng.normal(0.0003, 0.01, 500), index=dates)
    return returns


class TestAnnualizedReturn:
    def test_positive_drift_gives_positive_return(self, sample_returns):
        ann_ret = annualized_return(sample_returns)
        # With positive mean, annualized return should be positive
        assert ann_ret > 0

    def test_zero_returns_give_zero(self):
        zeros = pd.Series(np.zeros(252))
        assert annualized_return(zeros) == 0.0

    def test_empty_series(self):
        assert annualized_return(pd.Series([], dtype=float)) == 0.0


class TestSharpeRatio:
    def test_positive_excess_returns(self, sample_returns):
        sr = sharpe_ratio(sample_returns, rf_rate=0.0)
        # With positive drift and zero rf, Sharpe should be positive
        assert sr > 0

    def test_higher_rf_lowers_sharpe(self, sample_returns):
        sr_low = sharpe_ratio(sample_returns, rf_rate=0.0)
        sr_high = sharpe_ratio(sample_returns, rf_rate=0.10)
        assert sr_high < sr_low


class TestMaxDrawdown:
    def test_always_negative_or_zero(self, sample_returns):
        mdd = maximum_drawdown(sample_returns)
        assert mdd <= 0.0

    def test_constant_positive_returns_no_drawdown(self):
        returns = pd.Series(np.full(100, 0.01))
        mdd = maximum_drawdown(returns)
        assert mdd == 0.0

    def test_single_large_loss(self):
        returns = pd.Series([0.01, 0.01, -0.50, 0.01, 0.01])
        mdd = maximum_drawdown(returns)
        assert mdd < -0.45


class TestTrackingError:
    def test_identical_returns_zero_te(self):
        returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 252))
        te = tracking_error(returns, returns)
        assert te < 1e-10

    def test_different_returns_positive_te(self, sample_returns):
        other = pd.Series(
            np.random.default_rng(99).normal(0.0002, 0.01, 500),
            index=sample_returns.index
        )
        te = tracking_error(sample_returns, other)
        assert te > 0


class TestSortino:
    def test_all_positive_returns_infinite(self):
        returns = pd.Series(np.full(100, 0.01))
        sr = sortino_ratio(returns)
        assert sr == np.inf
