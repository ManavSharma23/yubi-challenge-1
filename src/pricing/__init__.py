"""Deterministic bond pricing, YTM/Z-spread root solvers, and risk metrics."""

from src.pricing.pricer import (
    compute_accrued_interest,
    price_batch_vectorized,
    price_bond,
    price_cash_flows,
)
from src.pricing.risk import compute_risk_metrics
from src.pricing.solvers import solve_ytm, solve_z_spread

__all__ = [
    "compute_accrued_interest",
    "compute_risk_metrics",
    "price_batch_vectorized",
    "price_bond",
    "price_cash_flows",
    "solve_ytm",
    "solve_z_spread",
]
