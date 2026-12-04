"""Property-based and financial invariant tests (parity, monotonicity, determinism, stress)."""

from datetime import date
from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from src.curves.interpolator import YieldCurve
from src.models.market import CurveNode, MarketSnapshot
from src.models.term_sheet import BondTermSheet, DayCount, RollRule
from src.pricing.pricer import price_batch_vectorized, price_bond
from src.engine.batch_runner import _prepare_padded_batch


def test_accounting_parity_and_determinism():
    bond = BondTermSheet(
        bond_id="INV-1",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=1000.0,
        coupon_rate=0.055,
        coupon_frequency=2,
        day_count=DayCount.ACT_365F,
    )
    market = MarketSnapshot(
        valuation_date=date(2026, 4, 10),
        curve_nodes=(CurveNode(0.5, 0.04), CurveNode(5.0, 0.05)),
    )
    r1 = price_bond(bond, market)
    r2 = price_bond(bond, market)
    assert r1 == r2  # Byte-identical determinism
    assert r1["dirty_price"] == pytest.approx(r1["clean_price"] + r1["accrued_interest"], abs=1e-12)


@given(
    r_low=st.floats(min_value=0.001, max_value=0.05, allow_nan=False, allow_infinity=False),
    delta_r=st.floats(min_value=0.001, max_value=0.05, allow_nan=False, allow_infinity=False),
    coupon=st.floats(min_value=0.0, max_value=0.12, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30)
def test_price_yield_monotonicity(r_low: float, delta_r: float, coupon: float):
    r_high = r_low + delta_r
    bond = BondTermSheet(
        bond_id="MONO",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=100.0,
        coupon_rate=coupon,
        coupon_frequency=2,
        roll_rule=RollRule.UNADJUSTED,
    )
    m_low = MarketSnapshot(
        valuation_date=date(2025, 6, 15),
        curve_nodes=(CurveNode(1.0, r_low), CurveNode(5.0, r_low)),
    )
    m_high = MarketSnapshot(
        valuation_date=date(2025, 6, 15),
        curve_nodes=(CurveNode(1.0, r_high), CurveNode(5.0, r_high)),
    )
    p_low = price_bond(bond, m_low)["dirty_price"]
    p_high = price_bond(bond, m_high)["dirty_price"]
    assert p_low > p_high


def test_vectorized_batch_parity_10000_bonds():
    bond = BondTermSheet(
        bond_id="STRESS",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        face_value=1000.0,
        coupon_rate=0.05,
        coupon_frequency=2,
    )
    market = MarketSnapshot(
        valuation_date=date(2026, 6, 15),
        curve_nodes=(CurveNode(0.5, 0.04), CurveNode(5.0, 0.05)),
    )
    curve = YieldCurve(market)
    scalar = price_bond(bond, market, curve=curve)

    bonds = [bond] * 10000
    cf_mat, time_mat, accrued_arr, face_arr = _prepare_padded_batch(bonds, market)
    dirty_arr, _, clean_arr = price_batch_vectorized(cf_mat, time_mat, accrued_arr, face_arr, curve)
    assert np.allclose(dirty_arr, scalar["dirty_price"], atol=1e-10)
    assert np.allclose(clean_arr, scalar["clean_price"], atol=1e-10)
