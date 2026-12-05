"""Constant-elasticity demand Q(P), clearing price P_clear, and yield elasticity."""

from __future__ import annotations

import math
from typing import Dict

from src.models.errors import ElasticityParameterError
from src.models.market import ElasticityParams


def evaluate_elasticity(
    clean_price: float,
    params: ElasticityParams,
    modified_duration: float = 0.0,
    ytm: float = 0.0,
) -> Dict[str, float]:
    """Compute demanded quantity Q(P), clearing price P_clear, and yield elasticity.

    Isolated from baseline convention-driven pricing so core valuation remains
    100% deterministic while surfacing market-clearing sensitivity.
    """
    if not math.isfinite(clean_price) or clean_price <= 0.0:
        raise ElasticityParameterError(
            f"clean_price must be finite and > 0 for elasticity evaluation, got {clean_price}"
        )

    try:
        demanded_qty = params.q0 * ((clean_price / params.p0) ** (-params.epsilon))
        clearing_price = params.p0 * ((params.target_qty / params.q0) ** (-1.0 / params.epsilon))
    except OverflowError as exc:
        raise ElasticityParameterError("Elasticity calculation overflowed") from exc
    if not all(math.isfinite(v) and v > 0.0 for v in (demanded_qty, clearing_price)):
        raise ElasticityParameterError("Demand and clearing price must be finite and > 0")
    # Since Q(P) = Q0 * (P/P0)^(-epsilon) with epsilon > 0, dQ/dP < 0 and dP/dy < 0,
    # so yield elasticity eta_y = (dQ/dy)*(y/Q) = +epsilon * D_mod * y > 0.
    yield_elasticity = params.epsilon * modified_duration * ytm

    if not (math.isfinite(demanded_qty) and math.isfinite(clearing_price) and math.isfinite(yield_elasticity)):
        raise ElasticityParameterError("Elasticity calculation overflowed/underflowed to non-finite value")

    return {
        "demanded_quantity": float(demanded_qty),
        "clearing_price": float(clearing_price),
        "yield_elasticity": float(yield_elasticity),
    }
