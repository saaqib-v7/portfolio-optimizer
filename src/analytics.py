"""Portfolio analytics: Sharpe, drawdown, tracking error, information ratio."""

import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute annualized geometric return from a series of periodic returns."""
    n = len(returns)
    if n == 0:
        return 0.0
    total = (1 + returns).prod()
    return total ** (periods_per_year / n) - 1


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized standard deviation of returns."""
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns: pd.Series, rf_rate: float = 0.0,
                 periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio."""
    excess = returns - rf_rate / periods_per_year
    if excess.std() == 0:
        return 0.0
    ann_ret = annualized_return(excess, periods_per_year)
    ann_vol = annualized_volatility(excess, periods_per_year)
    return ann_ret / ann_vol if ann_vol > 0 else 0.0


def maximum_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown."""
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()


def tracking_error(portfolio_returns: pd.Series,
                   benchmark_returns: pd.Series,
                   periods_per_year: int = 252) -> float:
    """Annualized tracking error relative to a benchmark."""
    active = portfolio_returns - benchmark_returns
    return active.std() * np.sqrt(periods_per_year)


def information_ratio(portfolio_returns: pd.Series,
                      benchmark_returns: pd.Series,
                      periods_per_year: int = 252) -> float:
    """Annualized information ratio."""
    active = portfolio_returns - benchmark_returns
    te = tracking_error(portfolio_returns, benchmark_returns, periods_per_year)
    if te == 0:
        return 0.0
    active_return = annualized_return(active, periods_per_year)
    return active_return / te


def sortino_ratio(returns: pd.Series, rf_rate: float = 0.0,
                  periods_per_year: int = 252) -> float:
    """Sortino ratio using downside deviation."""
    excess = returns - rf_rate / periods_per_year
    downside = excess[excess < 0]
    if len(downside) == 0:
        return np.inf
    downside_std = downside.std() * np.sqrt(periods_per_year)
    if downside_std == 0:
        return 0.0
    ann_ret = annualized_return(excess, periods_per_year)
    return ann_ret / downside_std


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Calmar ratio: annualized return / max drawdown."""
    mdd = maximum_drawdown(returns)
    if mdd == 0:
        return 0.0
    ann_ret = annualized_return(returns, periods_per_year)
    return ann_ret / abs(mdd)


def portfolio_summary(returns: pd.Series, benchmark_returns: pd.Series = None,
                      rf_rate: float = 0.0) -> dict:
    """Compute a full summary of portfolio statistics."""
    summary = {
        "annualized_return": annualized_return(returns),
        "annualized_volatility": annualized_volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns, rf_rate),
        "sortino_ratio": sortino_ratio(returns, rf_rate),
        "max_drawdown": maximum_drawdown(returns),
        "calmar_ratio": calmar_ratio(returns),
    }
    if benchmark_returns is not None:
        summary["tracking_error"] = tracking_error(returns, benchmark_returns)
        summary["information_ratio"] = information_ratio(returns, benchmark_returns)
    return summary
