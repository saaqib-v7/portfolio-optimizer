"""Mean-variance portfolio optimizer with constraint support.

Uses cvxpy for quadratic programming to solve the Markowitz problem
with various real-world constraints.
"""

import numpy as np
import pandas as pd
import cvxpy as cp
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OptimizationConstraints:
    """Constraints for portfolio optimization."""
    long_only: bool = True
    max_weight: float = 1.0           # per-asset cap
    min_weight: float = 0.0           # per-asset floor
    sector_caps: dict = field(default_factory=dict)  # sector -> max allocation
    turnover_limit: Optional[float] = None  # max total turnover
    current_weights: Optional[np.ndarray] = None  # for turnover constraint


@dataclass
class OptimizationResult:
    """Result of portfolio optimization."""
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    status: str


def optimize_mean_variance(expected_returns: np.ndarray,
                           covariance: np.ndarray,
                           risk_aversion: float = 1.0,
                           constraints: OptimizationConstraints = None,
                           sector_map: dict = None) -> OptimizationResult:
    """Solve the mean-variance optimization problem.

    Maximizes: mu'w - (lambda/2) * w'Sigma*w
    Subject to: sum(w) = 1, plus user constraints

    Args:
        expected_returns: Expected return vector (N,)
        covariance: Covariance matrix (N, N)
        risk_aversion: Risk aversion parameter (higher = more conservative)
        constraints: OptimizationConstraints object
        sector_map: Dict mapping asset index -> sector name

    Returns:
        OptimizationResult with optimal weights and portfolio stats
    """
    if constraints is None:
        constraints = OptimizationConstraints()

    N = len(expected_returns)
    w = cp.Variable(N)

    # Objective: maximize utility = return - risk_aversion/2 * variance
    portfolio_return = expected_returns @ w
    portfolio_variance = cp.quad_form(w, covariance)
    objective = cp.Maximize(portfolio_return - (risk_aversion / 2) * portfolio_variance)

    # Constraints
    constraint_list = [
        cp.sum(w) == 1.0,  # fully invested
    ]

    if constraints.long_only:
        constraint_list.append(w >= constraints.min_weight)

    constraint_list.append(w <= constraints.max_weight)

    # Sector constraints
    if constraints.sector_caps and sector_map:
        sectors = set(sector_map.values())
        for sector in sectors:
            if sector in constraints.sector_caps:
                indices = [i for i, s in sector_map.items() if s == sector]
                cap = constraints.sector_caps[sector]
                constraint_list.append(cp.sum(w[indices]) <= cap)

    # Turnover constraint
    if constraints.turnover_limit is not None and constraints.current_weights is not None:
        trades = cp.abs(w - constraints.current_weights)
        constraint_list.append(cp.sum(trades) <= constraints.turnover_limit)

    # Solve
    problem = cp.Problem(objective, constraint_list)
    problem.solve(solver=cp.OSQP, warm_start=True)

    if problem.status not in ("optimal", "optimal_inaccurate"):
        return OptimizationResult(
            weights=np.zeros(N),
            expected_return=0.0,
            volatility=0.0,
            sharpe_ratio=0.0,
            status=problem.status
        )

    opt_weights = w.value
    port_ret = float(expected_returns @ opt_weights)
    port_vol = float(np.sqrt(opt_weights @ covariance @ opt_weights))
    port_sharpe = port_ret / port_vol if port_vol > 0 else 0.0

    return OptimizationResult(
        weights=opt_weights,
        expected_return=port_ret,
        volatility=port_vol,
        sharpe_ratio=port_sharpe,
        status=problem.status
    )


def minimum_variance_portfolio(covariance: np.ndarray,
                               constraints: OptimizationConstraints = None) -> OptimizationResult:
    """Find the minimum variance portfolio."""
    N = covariance.shape[0]
    # Zero expected returns => optimizer minimizes variance only
    return optimize_mean_variance(
        expected_returns=np.zeros(N),
        covariance=covariance,
        risk_aversion=1.0,
        constraints=constraints
    )


def efficient_frontier(expected_returns: np.ndarray,
                       covariance: np.ndarray,
                       n_points: int = 50,
                       constraints: OptimizationConstraints = None) -> list:
    """Trace the efficient frontier by varying risk aversion.

    Returns:
        List of OptimizationResult objects along the frontier
    """
    # Use a range of risk aversion values from very aggressive to very conservative
    lambdas = np.logspace(-2, 3, n_points)
    frontier = []

    for lam in lambdas:
        result = optimize_mean_variance(
            expected_returns, covariance, risk_aversion=lam,
            constraints=constraints
        )
        if result.status in ("optimal", "optimal_inaccurate"):
            frontier.append(result)

    return frontier


def max_sharpe_portfolio(expected_returns: np.ndarray,
                         covariance: np.ndarray,
                         rf_rate: float = 0.0,
                         constraints: OptimizationConstraints = None) -> OptimizationResult:
    """Find the maximum Sharpe ratio portfolio.

    Uses the tangency portfolio approach: maximize (mu - rf) / sigma
    by reformulating as a QP.
    """
    N = len(expected_returns)
    excess_returns = expected_returns - rf_rate

    # Solve by sweeping risk aversion and picking highest Sharpe
    best = None
    for lam in np.logspace(-2, 3, 200):
        result = optimize_mean_variance(
            excess_returns, covariance, risk_aversion=lam,
            constraints=constraints
        )
        if result.status in ("optimal", "optimal_inaccurate"):
            sharpe = result.expected_return / result.volatility if result.volatility > 0 else 0
            if best is None or sharpe > best.sharpe_ratio:
                best = OptimizationResult(
                    weights=result.weights,
                    expected_return=float(expected_returns @ result.weights),
                    volatility=result.volatility,
                    sharpe_ratio=sharpe,
                    status=result.status
                )

    return best
