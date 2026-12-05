"""Zero-rate and log-linear discount factor curve interpolation."""

from __future__ import annotations

from functools import lru_cache
import numpy as np

from src.models.errors import NonFiniteMarketDataError
from src.models.market import (
    CompoundingConvention,
    InterpolationMethod,
    MarketSnapshot,
)


class YieldCurve:
    """Vectorized, immutable yield/discount-factor curve."""

    def __init__(self, snapshot: MarketSnapshot) -> None:
        tenors = np.array([n.tenor_years for n in snapshot.curve_nodes], dtype=np.float64)
        rates = np.array([n.zero_rate for n in snapshot.curve_nodes], dtype=np.float64)

        if tenors[0] > 0.0:
            tenors = np.insert(tenors, 0, 0.0)
            rates = np.insert(rates, 0, rates[0])

        dfs = self._rates_to_dfs(rates, tenors, snapshot.compounding)
        log_dfs = np.log(dfs)

        for arr in (tenors, rates, dfs, log_dfs):
            arr.flags.writeable = False
        object.__setattr__(self, "snapshot", snapshot)
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "dfs", dfs)
        object.__setattr__(self, "log_dfs", log_dfs)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"YieldCurve is immutable; cannot modify '{name}'")

    @staticmethod
    def _rates_to_dfs(
        rates: np.ndarray,
        tenors: np.ndarray,
        compounding: CompoundingConvention,
    ) -> np.ndarray:
        if compounding == CompoundingConvention.CONTINUOUS:
            dfs = np.exp(-rates * tenors)
        elif compounding == CompoundingConvention.ANNUAL:
            dfs = np.power(1.0 + rates, -tenors)
        else:  # SEMI_ANNUAL
            dfs = np.power(1.0 + 0.5 * rates, -2.0 * tenors)

        if not np.all(np.isfinite(dfs)) or np.any(dfs <= 0.0):
            raise NonFiniteMarketDataError("Computed discount factors must be finite and > 0")
        return dfs

    def discount_factors(self, times: np.ndarray) -> np.ndarray:
        """Return strictly positive discount factors DF(t) for array ``times``."""
        t = np.asarray(times, dtype=np.float64)
        if np.any(t < 0.0) or not np.all(np.isfinite(t)):
            raise NonFiniteMarketDataError("Time tenors must be finite and >= 0")

        if self.snapshot.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            log_df = np.interp(t, self.tenors, self.log_dfs)
            dfs = np.exp(log_df)
            # Hold the last zero rate flat beyond the final curve tenor
            extrap_mask = t > self.tenors[-1]
            if np.any(extrap_mask):
                t_ext = t[extrap_mask]
                r_last = np.full_like(t_ext, self.rates[-1])
                dfs[extrap_mask] = self._rates_to_dfs(r_last, t_ext, self.snapshot.compounding)
            return dfs

        # LINEAR_ZERO (np.interp holds rates[-1] flat beyond tenors[-1])
        interp_rates = np.interp(t, self.tenors, self.rates)
        return self._rates_to_dfs(interp_rates, t, self.snapshot.compounding)

    def discount_factors_with_spread(self, times: np.ndarray, z_spread: float) -> np.ndarray:
        """Return discount factors shifted by a continuous Z-spread."""
        t = np.asarray(times, dtype=np.float64)
        base_dfs = self.discount_factors(t)
        return base_dfs * np.exp(-z_spread * t)


@lru_cache(maxsize=256)
def build_curve(snapshot: MarketSnapshot) -> YieldCurve:
    """Build and cache a YieldCurve for an immutable MarketSnapshot."""
    return YieldCurve(snapshot)
