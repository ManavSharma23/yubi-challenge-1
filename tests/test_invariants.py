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


def test_worst_case_negative_rates_matured_bond_and_schema_forbid(tmp_path):
    from src.conventions.day_count import year_fraction
    from src.engine.batch_runner import run_batch
    from src.engine.cli import load_portfolio
    from src.models.market import ElasticityParams
    from pydantic import ValidationError as PydanticValidationError

    # 1. Negative rates: DF(t) > 1.0, finite price
    bond = BondTermSheet(
        bond_id="NEG-RATE",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        face_value=100.0,
        coupon_rate=0.02,
        coupon_frequency=2,
    )
    neg_market = MarketSnapshot(
        valuation_date=date(2025, 6, 15),
        curve_nodes=(CurveNode(0.5, -0.005), CurveNode(2.0, -0.005)),
    )
    res = price_bond(bond, neg_market)
    assert res["dirty_price"] > 100.0

    # 2. Matured bond in batch does not crash
    matured_market = MarketSnapshot(
        valuation_date=date(2028, 1, 15),
        curve_nodes=(CurveNode(0.5, 0.04),),
    )
    batch_res = run_batch([bond], matured_market, ElasticityParams(), warmup_runs=0)
    assert batch_res["valuations"][0]["status"] == "MATURED"

    # 3. 30/360 ISDA Feb maturity exception
    tau_mat = year_fraction(date(2025, 1, 31), date(2025, 2, 28), DayCount.THIRTY_360_ISDA, is_maturity=True)
    tau_reg = year_fraction(date(2025, 1, 31), date(2025, 2, 28), DayCount.THIRTY_360_ISDA, is_maturity=False)
    assert tau_mat == pytest.approx(28 / 360.0)
    assert tau_reg == pytest.approx(30 / 360.0)

    # 4. Misspelled field rejected by extra="forbid"
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"market": {"valuation_date": "2026-01-01", "curve_nodes": [{"tenor_years": 1.0, "zero_rate": 0.05}]}, "bonds": [{"bond_id": "X", "issue_date": "2025-01-01", "maturity_date": "2027-01-01", "coupon_rte": 0.05}]}')
    with pytest.raises(PydanticValidationError):
        load_portfolio(bad_json)


def test_regression_icma_accrued_curve_immutability_freq0_and_isda_mat():
    from src.curves.interpolator import build_curve
    from src.models.errors import ValidationError
    from src.models.term_sheet import CouponType, StubType
    from src.pricing.pricer import compute_accrued_interest
    from src.schedules.generator import generate_schedule

    # 1. ICMA long-stub accrued interest (Mar 1, 2025 -> Jan 1, 2026, settle Jun 1, 2025)
    icma_bond = BondTermSheet(
        bond_id="ICMA-ACC",
        issue_date=date(2025, 3, 1),
        maturity_date=date(2026, 1, 1),
        face_value=100.0,
        coupon_rate=0.06,
        coupon_frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        stub_type=StubType.LONG_FRONT,
        roll_rule=RollRule.UNADJUSTED,
    )
    sched = generate_schedule(icma_bond)
    acc = compute_accrued_interest(icma_bond, sched, date(2025, 6, 1))
    assert acc == pytest.approx(1.524861878, abs=1e-4)

    # 2. Cached curve arrays are read-only
    market = MarketSnapshot(valuation_date=date(2025, 6, 1), curve_nodes=(CurveNode(1.0, 0.05),))
    curve = build_curve(market)
    with pytest.raises(ValueError):
        curve.rates[0] = 0.99

    # 3. Frequency 0 rejected for FIXED, FLOATING, STEP_UP
    for ctype in (CouponType.FIXED, CouponType.FLOATING, CouponType.STEP_UP):
        with pytest.raises(ValidationError):
            BondTermSheet(
                bond_id="FREQ0",
                issue_date=date(2025, 1, 1),
                maturity_date=date(2026, 1, 1),
                coupon_type=ctype,
                coupon_frequency=0,
            )

    # 4. 30/360 ISDA Feb maturity exception through schedule path
    isda_bond = BondTermSheet(
        bond_id="ISDA-FEB",
        issue_date=date(2025, 1, 31),
        maturity_date=date(2025, 2, 28),
        face_value=100.0,
        coupon_rate=0.06,
        coupon_frequency=2,
        day_count=DayCount.THIRTY_360_ISDA,
        roll_rule=RollRule.UNADJUSTED,
    )
    isda_sched = generate_schedule(isda_bond)
    assert isda_sched[0].year_frac == pytest.approx(28 / 360.0)
