"""Immutable point-in-time market data and price elasticity parameter models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from typing import Tuple

from src.models.errors import ElasticityParameterError, NonFiniteMarketDataError


class CompoundingConvention(str, Enum):
    """Zero-rate compounding convention for discount factor conversion."""

    CONTINUOUS = "CONTINUOUS"
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"


class InterpolationMethod(str, Enum):
    """Supported yield/discount curve interpolation methods."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"


@dataclass(frozen=True)
class CurveNode:
    """Single tenor-rate point on a zero-coupon yield curve."""

    tenor_years: float
    zero_rate: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.tenor_years) or self.tenor_years < 0.0:
            raise NonFiniteMarketDataError(
                f"tenor_years must be finite and >= 0, got {self.tenor_years}"
            )
        if not math.isfinite(self.zero_rate):
            raise NonFiniteMarketDataError(
                f"zero_rate must be finite, got {self.zero_rate}"
            )


@dataclass(frozen=True)
class MarketSnapshot:
    """Immutable point-in-time market state for deterministic valuation."""

    valuation_date: date
    curve_nodes: Tuple[CurveNode, ...]
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF
    reference_rate: float = 0.04  # Benchmark rate for floating-rate notes

    def __post_init__(self) -> None:
        if not self.curve_nodes:
            raise NonFiniteMarketDataError("curve_nodes must not be empty")
        tenors = [n.tenor_years for n in self.curve_nodes]
        if any(t2 <= t1 for t1, t2 in zip(tenors, tenors[1:])):
            raise NonFiniteMarketDataError(
                "curve_nodes must be sorted in strictly increasing order of tenor_years"
            )
        if not math.isfinite(self.reference_rate):
            raise NonFiniteMarketDataError(
                f"reference_rate must be finite, got {self.reference_rate}"
            )


@dataclass(frozen=True)
class ElasticityParams:
    """Parameters for constant-elasticity demand and clearing price model."""

    p0: float = 100.0
    q0: float = 1000.0
    target_qty: float = 1000.0
    epsilon: float = 1.5  # Positive magnitude (downward-sloping demand Q ~ P^-epsilon)

    def __post_init__(self) -> None:
        for name, val in (
            ("p0", self.p0),
            ("q0", self.q0),
            ("target_qty", self.target_qty),
            ("epsilon", self.epsilon),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ElasticityParameterError(
                    f"Elasticity parameter '{name}' must be finite and > 0, got {val}"
                )
