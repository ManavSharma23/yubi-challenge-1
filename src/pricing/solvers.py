"""Bracketed Brent root solvers for Yield-to-Maturity (YTM) and Z-spread."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from src.curves.interpolator import YieldCurve
from src.models.errors import SolverConvergenceError


def solve_ytm(
    cash_flows: np.ndarray,
    times: np.ndarray,
    dirty_price: float,
    freq: int,
    face_value: float = 100.0,
    bracket: tuple[float, float] = (-0.50, 2.00),
    tol: float = 1e-8,
) -> float:
    """Solve for annualized Yield-to-Maturity (YTM) using bracketed Brent's method.

    ``dirty_price`` is expressed per 100 par; ``cash_flows`` are scaled to 100 par.
    """
    if cash_flows.size == 0:
        raise SolverConvergenceError("Cannot solve YTM with zero future cash flows")

    f = max(freq, 1)
    scaled_cfs = (cash_flows / face_value) * 100.0

    def objective(y: float) -> float:
        return float(np.sum(scaled_cfs * np.power(1.0 + y / f, -f * times)) - dirty_price)

    lo, hi = bracket
    try:
        ytm = float(brentq(objective, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
    except ValueError as exc:
        raise SolverConvergenceError(
            f"YTM solver failed to bracket root in [{lo}, {hi}] for dirty_price={dirty_price}"
        ) from exc

    residual = abs(objective(ytm))
    if residual >= tol:
        raise SolverConvergenceError(
            f"YTM solver residual {residual:.3e} exceeded tolerance {tol:.3e}"
        )
    return ytm


def solve_z_spread(
    cash_flows: np.ndarray,
    times: np.ndarray,
    curve: YieldCurve,
    dirty_price: float,
    face_value: float = 100.0,
    bracket: tuple[float, float] = (-0.50, 2.00),
    tol: float = 1e-8,
) -> float:
    """Solve for continuous Z-spread over ``curve`` matching ``dirty_price`` (per 100 par)."""
    if cash_flows.size == 0:
        raise SolverConvergenceError("Cannot solve Z-spread with zero future cash flows")

    scaled_cfs = (cash_flows / face_value) * 100.0
    base_dfs = curve.discount_factors(times)

    def objective(z: float) -> float:
        return float(np.sum(scaled_cfs * base_dfs * np.exp(-z * times)) - dirty_price)

    lo, hi = bracket
    try:
        z_spread = float(brentq(objective, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
    except ValueError as exc:
        raise SolverConvergenceError(
            f"Z-spread solver failed to bracket root in [{lo}, {hi}]"
        ) from exc

    residual = abs(objective(z_spread))
    if residual >= tol:
        raise SolverConvergenceError(
            f"Z-spread solver residual {residual:.3e} exceeded tolerance {tol:.3e}"
        )
    return z_spread
