"""Dirty price, accrued interest, clean price, and vectorized batch pricer."""

from __future__ import annotations

from datetime import date
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from src.conventions.day_count import year_fraction
from src.curves.interpolator import YieldCurve, build_curve
from src.models.errors import InvalidDateRangeError
from src.models.market import MarketSnapshot
from src.models.term_sheet import BondTermSheet, CouponType
from src.schedules.generator import CashFlowPeriod, generate_schedule


def compute_accrued_interest(
    term_sheet: BondTermSheet,
    schedule: Tuple[CashFlowPeriod, ...],
    settlement_date: date,
) -> float:
    """Compute accrued interest per 100 par at ``settlement_date``."""
    if term_sheet.coupon_type == CouponType.ZERO or term_sheet.coupon_frequency == 0:
        return 0.0
    if settlement_date <= term_sheet.issue_date or settlement_date >= term_sheet.maturity_date:
        return 0.0

    for period in schedule:
        if period.payment_date == settlement_date:
            return 0.0
        if period.accrual_end <= settlement_date < period.payment_date:
            # Rolled coupon date: coupon is still unpaid, so full period interest has accrued
            accrued_raw = period.notional_start * period.coupon_rate * period.year_frac
            return (accrued_raw / term_sheet.face_value) * 100.0
        if period.accrual_start <= settlement_date < period.accrual_end:
            if period.icma_sub_periods:
                tau_acc = sum(
                    year_fraction(
                        sub_s, min(settlement_date, sub_e), term_sheet.day_count,
                        ref_start=ref_s, ref_end=ref_e, frequency=max(term_sheet.coupon_frequency, 1),
                    )
                    for sub_s, sub_e, ref_s, ref_e in period.icma_sub_periods
                    if sub_s < settlement_date
                )
            else:
                tau_acc = year_fraction(
                    period.accrual_start,
                    settlement_date,
                    term_sheet.day_count,
                    ref_start=period.accrual_start,
                    ref_end=period.accrual_end,
                    frequency=max(term_sheet.coupon_frequency, 1),
                )
            accrued_raw = period.notional_start * period.coupon_rate * tau_acc
            return (accrued_raw / term_sheet.face_value) * 100.0

    return 0.0


def price_cash_flows(
    cash_flows: np.ndarray,
    dfs: np.ndarray,
    accrued: float,
    face_value: float = 100.0,
) -> Dict[str, float]:
    """Compute dirty price, accrued interest, and clean price per 100 par."""
    pv_raw = float(np.dot(cash_flows, dfs))
    dirty_price = (pv_raw / face_value) * 100.0
    clean_price = dirty_price - accrued
    return {
        "dirty_price": dirty_price,
        "accrued_interest": accrued,
        "clean_price": clean_price,
    }


def extract_future_cash_flows(
    term_sheet: BondTermSheet,
    schedule: Tuple[CashFlowPeriod, ...],
    settlement_date: date,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (cash_flows, times_in_years) for payments strictly after ``settlement_date``."""
    future = [p for p in schedule if p.payment_date > settlement_date]
    if not future:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    cfs = np.array([p.total_cash_flow for p in future], dtype=np.float64)
    # Use a single consistent curve time basis (ACT/365F) separate from coupon accrual day-count
    times = np.array(
        [(p.payment_date - settlement_date).days / 365.0 for p in future],
        dtype=np.float64,
    )
    return cfs, times


def price_bond(
    term_sheet: BondTermSheet,
    market: MarketSnapshot,
    curve: Optional[YieldCurve] = None,
) -> Dict[str, float]:
    """Price a single bond deterministically against ``market``."""
    if market.valuation_date >= term_sheet.maturity_date:
        raise InvalidDateRangeError(
            f"valuation_date ({market.valuation_date}) must precede "
            f"maturity_date ({term_sheet.maturity_date}) for bond {term_sheet.bond_id}"
        )

    yc = curve if curve is not None else build_curve(market)
    schedule = generate_schedule(term_sheet, reference_rate=market.reference_rate)
    cfs, times = extract_future_cash_flows(term_sheet, schedule, market.valuation_date)
    dfs = yc.discount_factors(times)
    accrued = compute_accrued_interest(term_sheet, schedule, market.valuation_date)
    return price_cash_flows(cfs, dfs, accrued, face_value=term_sheet.face_value)


def price_batch_vectorized(
    cash_flow_matrix: np.ndarray,
    time_matrix: np.ndarray,
    accrued_array: np.ndarray,
    face_values: np.ndarray,
    curve: YieldCurve,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy batch pricer over a padded (N, M) cash-flow matrix.

    Returns (dirty_prices, accrued_array, clean_prices) per 100 par.
    """
    dfs = curve.discount_factors(time_matrix)
    pv_raw = np.einsum("ij,ij->i", cash_flow_matrix, dfs)
    dirty_prices = (pv_raw / face_values) * 100.0
    clean_prices = dirty_prices - accrued_array
    return dirty_prices, accrued_array, clean_prices
