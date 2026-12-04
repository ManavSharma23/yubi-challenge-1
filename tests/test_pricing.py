"""Unit tests for bond pricing, YTM round-trip, Z-spread, and risk metrics."""

from datetime import date
import pytest

from src.curves.interpolator import YieldCurve
from src.models.market import CompoundingConvention, CurveNode, MarketSnapshot
from src.models.term_sheet import BondTermSheet, CouponType, DayCount, RollRule
from src.pricing.pricer import extract_future_cash_flows, price_bond
from src.pricing.risk import compute_risk_metrics
from src.pricing.solvers import solve_ytm, solve_z_spread
from src.schedules.generator import generate_schedule


def test_par_bond_prices_at_100_on_coupon_date():
    # Semi-annual 6% coupon bond priced at flat 6% semi-annual yield on issue date
    bond = BondTermSheet(
        bond_id="PAR-5Y",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=100.0,
        coupon_rate=0.06,
        coupon_frequency=2,
        day_count=DayCount.THIRTY_360_US,
        roll_rule=RollRule.UNADJUSTED,
    )
    market = MarketSnapshot(
        valuation_date=date(2025, 1, 15),
        curve_nodes=(
            CurveNode(0.5, 0.06),
            CurveNode(5.0, 0.06),
        ),
        compounding=CompoundingConvention.SEMI_ANNUAL,
    )
    res = price_bond(bond, market)
    assert res["accrued_interest"] == pytest.approx(0.0, abs=1e-12)
    assert res["dirty_price"] == pytest.approx(100.0, abs=1e-3)
    assert res["clean_price"] == pytest.approx(100.0, abs=1e-3)


def test_ytm_and_z_spread_round_trip():
    bond = BondTermSheet(
        bond_id="RT-3Y",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=1000.0,
        coupon_rate=0.05,
        coupon_frequency=2,
        day_count=DayCount.ACT_365F,
        roll_rule=RollRule.UNADJUSTED,
    )
    market = MarketSnapshot(
        valuation_date=date(2025, 6, 15),
        curve_nodes=(
            CurveNode(0.5, 0.04),
            CurveNode(3.0, 0.05),
        ),
    )
    curve = YieldCurve(market)
    sched = generate_schedule(bond)
    cfs, times = extract_future_cash_flows(bond, sched, market.valuation_date)
    res = price_bond(bond, market, curve=curve)

    ytm = solve_ytm(cfs, times, res["dirty_price"], freq=2, face_value=bond.face_value)
    assert 0.03 < ytm < 0.07

    z = solve_z_spread(cfs, times, curve, res["dirty_price"], face_value=bond.face_value)
    assert z == pytest.approx(0.0, abs=1e-10)

    risk = compute_risk_metrics(cfs, times, res["dirty_price"], ytm, freq=2, face_value=bond.face_value)
    assert risk["macaulay_duration"] > risk["modified_duration"] > 0.0
    assert risk["convexity"] > 0.0
    assert risk["dv01"] > 0.0


def test_curve_extrapolation_beyond_last_tenor():
    market = MarketSnapshot(
        valuation_date=date(2025, 1, 15),
        curve_nodes=(CurveNode(1.0, 0.04), CurveNode(5.0, 0.05)),
    )
    curve = YieldCurve(market)
    import numpy as np
    dfs = curve.discount_factors(np.array([5.0, 10.0, 30.0]))
    assert np.all(np.isfinite(dfs))
    assert np.all((dfs > 0.0) & (dfs <= 1.0))
    # Flat log-DF extrapolation clamps at the last node's DF
    assert dfs[1] == pytest.approx(dfs[0])
    assert dfs[2] == pytest.approx(dfs[0])
