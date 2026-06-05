"""Market data loading, cleaning, and synthetic data generation."""

import numpy as np
import pandas as pd
from typing import Optional


def generate_synthetic_returns(n_assets: int = 20,
                               n_periods: int = 2520,
                               seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic daily returns for testing.

    Uses a factor structure to create correlated returns with
    realistic volatility levels.
    """
    rng = np.random.default_rng(seed)

    # 4 latent factors
    n_factors = 4
    factor_vols = np.array([0.15, 0.12, 0.10, 0.08]) / np.sqrt(252)
    factor_returns = rng.normal(0, 1, (n_periods, n_factors)) * factor_vols

    # Random factor loadings
    loadings = rng.uniform(0.3, 1.5, (n_assets, n_factors))
    # Some negative loadings for diversity
    loadings[rng.random((n_assets, n_factors)) < 0.2] *= -1

    # Idiosyncratic returns
    specific_vols = rng.uniform(0.10, 0.35, n_assets) / np.sqrt(252)
    specific_returns = rng.normal(0, 1, (n_periods, n_assets)) * specific_vols

    # Small positive drift
    drift = rng.uniform(0.02, 0.12, n_assets) / 252

    # Combine
    systematic = factor_returns @ loadings.T
    returns = drift + systematic + specific_returns

    # Asset names
    tickers = [f"ASSET_{i:02d}" for i in range(n_assets)]
    dates = pd.bdate_range("2014-01-02", periods=n_periods)

    return pd.DataFrame(returns, index=dates, columns=tickers)


def generate_factor_returns(n_periods: int = 2520,
                            seed: int = 42) -> pd.DataFrame:
    """Generate synthetic Fama-French + Momentum factor returns."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-02", periods=n_periods)

    # Daily factor premia (annualized: MKT~6%, SMB~2%, HML~3%, MOM~4%)
    factor_means = np.array([0.06, 0.02, 0.03, 0.04]) / 252
    factor_vols = np.array([0.16, 0.10, 0.10, 0.14]) / np.sqrt(252)

    returns = rng.normal(factor_means, factor_vols, (n_periods, 4))

    return pd.DataFrame(
        returns, index=dates,
        columns=["MKT", "SMB", "HML", "MOM"]
    )


def generate_sector_map(n_assets: int = 20, seed: int = 42) -> dict:
    """Generate random sector assignments."""
    rng = np.random.default_rng(seed)
    sectors = ["Technology", "Healthcare", "Financials", "Energy", "Consumer"]
    assignments = rng.choice(sectors, size=n_assets)
    return {i: assignments[i] for i in range(n_assets)}


def clean_returns(returns: pd.DataFrame,
                  max_missing_pct: float = 0.1,
                  winsorize_std: float = 5.0) -> pd.DataFrame:
    """Clean return data: handle missing values and outliers.

    Args:
        returns: Raw returns DataFrame
        max_missing_pct: Drop columns with more than this fraction missing
        winsorize_std: Clip returns beyond this many standard deviations
    """
    # Drop columns with too many missing values
    missing_pct = returns.isna().mean()
    valid_cols = missing_pct[missing_pct <= max_missing_pct].index
    cleaned = returns[valid_cols].copy()

    # Forward-fill then back-fill small gaps
    cleaned = cleaned.ffill(limit=5).bfill(limit=5)

    # Drop any remaining NaN rows
    cleaned = cleaned.dropna()

    # Winsorize outliers
    if winsorize_std > 0:
        for col in cleaned.columns:
            mu = cleaned[col].mean()
            sigma = cleaned[col].std()
            lower = mu - winsorize_std * sigma
            upper = mu + winsorize_std * sigma
            cleaned[col] = cleaned[col].clip(lower, upper)

    return cleaned


def compute_expected_returns(returns: pd.DataFrame,
                             method: str = "historical",
                             halflife: Optional[int] = None) -> np.ndarray:
    """Estimate expected returns.

    Args:
        returns: Historical returns
        method: "historical" for simple mean, "ewma" for exponentially weighted
        halflife: Halflife for EWMA method
    """
    if method == "historical":
        return returns.mean().values * 252  # annualize

    elif method == "ewma":
        hl = halflife or 60
        ewma_mean = returns.ewm(halflife=hl).mean().iloc[-1]
        return ewma_mean.values * 252

    else:
        raise ValueError(f"Unknown method: {method}")
