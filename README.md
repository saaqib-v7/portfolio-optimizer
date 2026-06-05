# Portfolio Optimization & Factor Risk Model

A Python library for mean-variance portfolio optimization with multi-factor risk modelling. I built this to get hands-on with the math behind portfolio construction -- Markowitz optimization, factor decomposition, and performance attribution -- rather than just using off-the-shelf tools that hide everything behind an API call.

The optimizer supports long-only constraints, sector caps, and turnover limits via quadratic programming. The risk model implements Fama-French three-factor plus momentum, with covariance estimation using both Ledoit-Wolf shrinkage and exponentially weighted moving averages. There's also a simple backtesting engine with rolling-window rebalancing and Brinson-style attribution.

The code is structured so that you can swap out the risk model, add new constraints, or change the rebalancing logic without touching the rest of the pipeline. I tried to keep things readable rather than clever -- most of the interesting parts are in the optimizer and factor model modules.

## Building and running

You need Python 3.10+ and the dependencies in requirements.txt:

```
pip install -r requirements.txt
pytest tests/
```

To run the example backtest:

```
python -m src.backtest --start 2015-01-01 --end 2023-12-31 --rebalance monthly
```

## Structure

- `src/optimizer.py` -- mean-variance optimizer with constraint support
- `src/factor_model.py` -- multi-factor risk model and covariance estimation
- `src/backtest.py` -- rolling-window backtesting framework
- `src/attribution.py` -- Brinson performance attribution
- `src/data.py` -- market data loading and cleaning utilities
- `src/analytics.py` -- portfolio analytics (Sharpe, drawdown, tracking error, etc.)
- `tests/` -- unit tests and property-based tests

## Notes

The sample data in `data/` is synthetic (generated from realistic distributions) so the project runs standalone without needing API keys or paid data feeds. The factor loadings won't match published values but the math is correct.
