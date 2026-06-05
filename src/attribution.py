"""Brinson-style performance attribution.

Decomposes active return into allocation, selection, and interaction effects.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class AttributionResult:
    """Attribution decomposition for a single period."""
    allocation_effect: float
    selection_effect: float
    interaction_effect: float
    total_active: float
    sector_allocation: dict
    sector_selection: dict


def brinson_attribution(portfolio_weights: np.ndarray,
                        benchmark_weights: np.ndarray,
                        portfolio_returns: np.ndarray,
                        benchmark_returns: np.ndarray,
                        sector_map: dict) -> AttributionResult:
    """Single-period Brinson-Fachler attribution.

    Decomposes active return = R_p - R_b into:
    - Allocation: overweight/underweight in outperforming sectors
    - Selection: stock picking within sectors
    - Interaction: combined effect

    Args:
        portfolio_weights: Portfolio weights per asset
        benchmark_weights: Benchmark weights per asset
        portfolio_returns: Asset returns in portfolio
        benchmark_returns: Asset returns in benchmark
        sector_map: Dict mapping asset index -> sector name
    """
    sectors = sorted(set(sector_map.values()))
    N = len(portfolio_weights)

    # Aggregate to sector level
    port_sector_weights = {}
    bench_sector_weights = {}
    port_sector_returns = {}
    bench_sector_returns = {}

    for sector in sectors:
        indices = [i for i in range(N) if sector_map.get(i) == sector]
        pw = sum(portfolio_weights[i] for i in indices)
        bw = sum(benchmark_weights[i] for i in indices)

        port_sector_weights[sector] = pw
        bench_sector_weights[sector] = bw

        # Weighted average returns within sector
        if pw > 0:
            port_sector_returns[sector] = sum(
                portfolio_weights[i] * portfolio_returns[i] for i in indices
            ) / pw
        else:
            port_sector_returns[sector] = 0.0

        if bw > 0:
            bench_sector_returns[sector] = sum(
                benchmark_weights[i] * benchmark_returns[i] for i in indices
            ) / bw
        else:
            bench_sector_returns[sector] = 0.0

    # Total benchmark return
    total_bench_return = sum(
        bench_sector_weights[s] * bench_sector_returns[s] for s in sectors
    )

    # Decompose by sector
    sector_allocation = {}
    sector_selection = {}
    total_allocation = 0.0
    total_selection = 0.0
    total_interaction = 0.0

    for sector in sectors:
        wp = port_sector_weights[sector]
        wb = bench_sector_weights[sector]
        rp = port_sector_returns[sector]
        rb = bench_sector_returns[sector]

        # Allocation: (wp - wb) * (rb - R_b)
        alloc = (wp - wb) * (rb - total_bench_return)
        # Selection: wb * (rp - rb)
        sel = wb * (rp - rb)
        # Interaction: (wp - wb) * (rp - rb)
        inter = (wp - wb) * (rp - rb)

        sector_allocation[sector] = alloc
        sector_selection[sector] = sel

        total_allocation += alloc
        total_selection += sel
        total_interaction += inter

    total_active = total_allocation + total_selection + total_interaction

    return AttributionResult(
        allocation_effect=total_allocation,
        selection_effect=total_selection,
        interaction_effect=total_interaction,
        total_active=total_active,
        sector_allocation=sector_allocation,
        sector_selection=sector_selection
    )


def multi_period_attribution(portfolio_weights_series: list,
                             benchmark_weights_series: list,
                             portfolio_returns_series: list,
                             benchmark_returns_series: list,
                             sector_map: dict) -> list:
    """Run attribution over multiple periods.

    Returns list of AttributionResult, one per period.
    """
    results = []
    for pw, bw, pr, br in zip(
        portfolio_weights_series,
        benchmark_weights_series,
        portfolio_returns_series,
        benchmark_returns_series
    ):
        result = brinson_attribution(pw, bw, pr, br, sector_map)
        results.append(result)
    return results
