"""Multi-factor risk model with covariance estimation.

Implements Fama-French 3-factor + momentum, with Ledoit-Wolf shrinkage
and EWMA covariance estimation.
"""

import numpy as np
import pandas as pd
from numpy.linalg import inv


def estimate_factor_loadings(returns: pd.DataFrame,
                             factor_returns: pd.DataFrame) -> pd.DataFrame:
    """Estimate factor loadings (betas) via OLS regression for each asset.

    Args:
        returns: Asset returns, shape (T, N)
        factor_returns: Factor returns, shape (T, K)

    Returns:
        DataFrame of factor loadings, shape (N, K)
    """
    # Add intercept
    X = factor_returns.values
    T, K = X.shape
    X_with_intercept = np.column_stack([np.ones(T), X])

    N = returns.shape[1]
    betas = np.zeros((N, K))
    residuals = np.zeros((T, N))

    for i in range(N):
        y = returns.iloc[:, i].values
        # OLS: beta = (X'X)^-1 X'y
        XtX_inv = inv(X_with_intercept.T @ X_with_intercept)
        params = XtX_inv @ (X_with_intercept.T @ y)
        betas[i, :] = params[1:]  # exclude intercept
        residuals[:, i] = y - X_with_intercept @ params

    loadings = pd.DataFrame(
        betas,
        index=returns.columns,
        columns=factor_returns.columns
    )
    return loadings, residuals


def factor_covariance(factor_returns: pd.DataFrame) -> np.ndarray:
    """Compute factor covariance matrix."""
    return factor_returns.cov().values


def specific_risk(residuals: np.ndarray) -> np.ndarray:
    """Compute diagonal specific (idiosyncratic) risk matrix."""
    # Variance of residuals for each asset
    return np.diag(np.var(residuals, axis=0, ddof=1))


def build_covariance_matrix(loadings: pd.DataFrame,
                            factor_cov: np.ndarray,
                            specific_var: np.ndarray) -> np.ndarray:
    """Build full covariance matrix from factor model.

    Sigma = B * F * B' + D
    where B = loadings, F = factor covariance, D = specific risk diagonal
    """
    B = loadings.values
    return B @ factor_cov @ B.T + specific_var


def ledoit_wolf_shrinkage(returns: pd.DataFrame) -> np.ndarray:
    """Ledoit-Wolf shrinkage estimator for covariance.

    Shrinks sample covariance towards scaled identity matrix.
    """
    X = returns.values
    T, N = X.shape

    # Demean
    X_centered = X - X.mean(axis=0)

    # Sample covariance
    S = (X_centered.T @ X_centered) / T

    # Shrinkage target: scaled identity
    mu = np.trace(S) / N
    target = mu * np.eye(N)

    # Compute optimal shrinkage intensity
    # Using the analytical formula from Ledoit & Wolf (2004)
    delta = S - target
    sum_sq = np.sum(delta ** 2)  # ||S - target||^2_F

    # Estimate of pi (sum of asymptotic variances)
    pi_hat = 0.0
    for t in range(T):
        xt = X_centered[t, :].reshape(-1, 1)
        sample_t = xt @ xt.T - S
        pi_hat += np.sum(sample_t ** 2)
    pi_hat /= T ** 2

    # Shrinkage intensity
    kappa = (pi_hat / sum_sq) if sum_sq > 0 else 1.0
    shrinkage = max(0.0, min(1.0, kappa / T))

    return (1 - shrinkage) * S + shrinkage * target


def ewma_covariance(returns: pd.DataFrame,
                    halflife: int = 60) -> np.ndarray:
    """Exponentially weighted moving average covariance estimation.

    Args:
        returns: Asset returns DataFrame
        halflife: Halflife in periods for exponential decay

    Returns:
        EWMA covariance matrix
    """
    lam = 1 - np.log(2) / halflife
    X = returns.values
    T, N = X.shape

    # Demean using EWMA mean
    weights = np.array([lam ** (T - 1 - t) for t in range(T)])
    weights /= weights.sum()

    mean = weights @ X
    X_centered = X - mean

    # EWMA covariance
    cov = np.zeros((N, N))
    for t in range(T):
        xt = X_centered[t, :].reshape(-1, 1)
        cov += weights[t] * (xt @ xt.T)

    # Rescale to be unbiased
    w_sum_sq = np.sum(weights ** 2)
    cov /= (1 - w_sum_sq)

    return cov


class FactorRiskModel:
    """Complete factor risk model combining loadings, factor covariance,
    and specific risk into a usable covariance estimate."""

    def __init__(self, returns: pd.DataFrame, factor_returns: pd.DataFrame,
                 cov_method: str = "factor"):
        """
        Args:
            returns: Asset returns (T, N)
            factor_returns: Factor returns (T, K)
            cov_method: One of "factor", "shrinkage", "ewma"
        """
        self.asset_names = returns.columns.tolist()
        self.factor_names = factor_returns.columns.tolist()

        self.loadings, self._residuals = estimate_factor_loadings(
            returns, factor_returns
        )
        self._factor_cov = factor_covariance(factor_returns)
        self._specific_var = specific_risk(self._residuals)

        if cov_method == "factor":
            self.covariance = build_covariance_matrix(
                self.loadings, self._factor_cov, self._specific_var
            )
        elif cov_method == "shrinkage":
            self.covariance = ledoit_wolf_shrinkage(returns)
        elif cov_method == "ewma":
            self.covariance = ewma_covariance(returns)
        else:
            raise ValueError(f"Unknown cov_method: {cov_method}")

    def asset_risk(self) -> pd.Series:
        """Annualized volatility for each asset."""
        variances = np.diag(self.covariance)
        return pd.Series(
            np.sqrt(variances) * np.sqrt(252),
            index=self.asset_names
        )

    def factor_exposures(self) -> pd.DataFrame:
        """Return factor loadings."""
        return self.loadings

    def systematic_risk(self) -> np.ndarray:
        """Systematic component of covariance: B * F * B'."""
        B = self.loadings.values
        return B @ self._factor_cov @ B.T

    def idiosyncratic_risk(self) -> np.ndarray:
        """Idiosyncratic (specific) risk diagonal."""
        return self._specific_var
