"""Rolling-window backtesting framework with rebalancing and transaction costs."""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional

from .optimizer import optimize_mean_variance, OptimizationConstraints
from .factor_model import FactorRiskModel
from .analytics import portfolio_summary
from .data import compute_expected_returns


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    lookback_window: int = 252        # days for estimation
    rebalance_frequency: str = "monthly"  # "daily", "weekly", "monthly"
    risk_aversion: float = 2.0
    transaction_cost_bps: float = 10.0  # basis points per trade
    cov_method: str = "shrinkage"     # "factor", "shrinkage", "ewma"
    constraints: OptimizationConstraints = None

    def __post_init__(self):
        if self.constraints is None:
            self.constraints = OptimizationConstraints(
                long_only=True,
                max_weight=0.15,
                turnover_limit=0.5
            )


@dataclass
class BacktestResult:
    """Results of a backtest run."""
    returns: pd.Series
    weights_history: pd.DataFrame
    turnover: pd.Series
    transaction_costs: pd.Series
    summary: dict


def _get_rebalance_dates(dates: pd.DatetimeIndex,
                         frequency: str) -> list:
    """Get indices where rebalancing should occur."""
    if frequency == "daily":
        return list(range(len(dates)))
    elif frequency == "weekly":
        # Rebalance on Mondays (or first day of each week)
        rebal = [0]
        for i in range(1, len(dates)):
            if dates[i].isocalendar()[1] != dates[i-1].isocalendar()[1]:
                rebal.append(i)
        return rebal
    elif frequency == "monthly":
        rebal = [0]
        for i in range(1, len(dates)):
            if dates[i].month != dates[i-1].month:
                rebal.append(i)
        return rebal
    else:
        raise ValueError(f"Unknown frequency: {frequency}")


def run_backtest(returns: pd.DataFrame,
                 factor_returns: pd.DataFrame,
                 config: BacktestConfig = None) -> BacktestResult:
    """Run a rolling-window portfolio optimization backtest.

    Args:
        returns: Full history of asset returns (T, N)
        factor_returns: Factor returns aligned with asset returns
        config: BacktestConfig

    Returns:
        BacktestResult with performance metrics
    """
    if config is None:
        config = BacktestConfig()

    T, N = returns.shape
    start_idx = config.lookback_window
    dates = returns.index[start_idx:]

    rebalance_indices = _get_rebalance_dates(dates, config.rebalance_frequency)

    # Initialize equal weights
    current_weights = np.ones(N) / N
    portfolio_returns = []
    weights_history = []
    turnover_series = []
    cost_series = []

    for i in range(len(dates)):
        actual_idx = start_idx + i
        day_return = returns.iloc[actual_idx].values

        # Check if rebalance day
        if i in rebalance_indices:
            # Estimation window
            window_start = actual_idx - config.lookback_window
            hist_returns = returns.iloc[window_start:actual_idx]
            hist_factors = factor_returns.iloc[window_start:actual_idx]

            # Build risk model
            risk_model = FactorRiskModel(
                hist_returns, hist_factors, cov_method=config.cov_method
            )

            # Expected returns
            mu = compute_expected_returns(hist_returns, method="ewma", halflife=60)

            # Set current weights for turnover constraint
            config.constraints.current_weights = current_weights

            # Optimize
            result = optimize_mean_variance(
                expected_returns=mu,
                covariance=risk_model.covariance,
                risk_aversion=config.risk_aversion,
                constraints=config.constraints
            )

            if result.status in ("optimal", "optimal_inaccurate"):
                new_weights = result.weights
                # Turnover
                turnover = np.sum(np.abs(new_weights - current_weights))
                # Transaction costs
                cost = turnover * config.transaction_cost_bps / 10000.0

                current_weights = new_weights
                turnover_series.append(turnover)
                cost_series.append(cost)
            else:
                turnover_series.append(0.0)
                cost_series.append(0.0)
        else:
            turnover_series.append(0.0)
            cost_series.append(0.0)

        # Portfolio return for the day
        port_ret = current_weights @ day_return - cost_series[-1]
        portfolio_returns.append(port_ret)
        weights_history.append(current_weights.copy())

        # Drift weights forward (no rebalance between periods)
        drifted = current_weights * (1 + day_return)
        current_weights = drifted / drifted.sum()

    # Assemble results
    port_returns_series = pd.Series(portfolio_returns, index=dates, name="portfolio")
    weights_df = pd.DataFrame(weights_history, index=dates, columns=returns.columns)
    turnover_s = pd.Series(turnover_series, index=dates, name="turnover")
    cost_s = pd.Series(cost_series, index=dates, name="costs")

    # Equal-weight benchmark
    benchmark_returns = returns.iloc[start_idx:].mean(axis=1)
    summary = portfolio_summary(port_returns_series, benchmark_returns)

    return BacktestResult(
        returns=port_returns_series,
        weights_history=weights_df,
        turnover=turnover_s,
        transaction_costs=cost_s,
        summary=summary
    )


if __name__ == "__main__":
    import argparse
    from .data import generate_synthetic_returns, generate_factor_returns

    parser = argparse.ArgumentParser(description="Run portfolio backtest")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument("--rebalance", default="monthly",
                        choices=["daily", "weekly", "monthly"])
    args = parser.parse_args()

    # Generate data
    returns = generate_synthetic_returns(n_assets=20, n_periods=2520)
    factors = generate_factor_returns(n_periods=2520)

    config = BacktestConfig(rebalance_frequency=args.rebalance)
    result = run_backtest(returns, factors, config)

    print("Backtest Summary:")
    for k, v in result.summary.items():
        print(f"  {k}: {v:.4f}")
