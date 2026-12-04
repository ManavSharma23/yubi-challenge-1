"""Unit tests for schedule generation, stubs, and amortizing cash flows."""

from datetime import date
import pytest

from src.models.term_sheet import BondTermSheet, CouponType, DayCount, RollRule, StubType
from src.schedules.generator import generate_schedule


def test_regular_semiannual_schedule():
    bond = BondTermSheet(
        bond_id="REG-2Y",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        face_value=1000.0,
        coupon_rate=0.05,
        coupon_frequency=2,
        day_count=DayCount.THIRTY_360_US,
        roll_rule=RollRule.UNADJUSTED,
    )
    sched = generate_schedule(bond)
    assert len(sched) == 4
    assert sched[-1].principal_redemption == pytest.approx(1000.0)
    assert sum(p.principal_redemption for p in sched) == pytest.approx(1000.0)


def test_short_front_stub():
    bond = BondTermSheet(
        bond_id="STUB-SF",
        issue_date=date(2025, 3, 1),
        maturity_date=date(2026, 6, 1),
        face_value=100.0,
        coupon_rate=0.06,
        coupon_frequency=2,
        stub_type=StubType.SHORT_FRONT,
        roll_rule=RollRule.UNADJUSTED,
    )
    sched = generate_schedule(bond)
    assert sched[0].accrual_start == date(2025, 3, 1)
    assert sched[0].accrual_end == date(2025, 6, 1)
    assert len(sched) == 3


def test_amortizing_schedule_principal_conservation():
    bond = BondTermSheet(
        bond_id="AMORT-2Y",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        face_value=1000.0,
        coupon_rate=0.06,
        coupon_frequency=2,
        amortization_pct=0.20,
        roll_rule=RollRule.UNADJUSTED,
    )
    sched = generate_schedule(bond)
    assert len(sched) == 4
    assert sched[0].principal_redemption == pytest.approx(200.0)
    assert sched[-1].principal_redemption == pytest.approx(400.0)
    assert sum(p.principal_redemption for p in sched) == pytest.approx(1000.0)


def test_zero_coupon_schedule():
    bond = BondTermSheet(
        bond_id="ZERO-1Y",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 1, 1),
        face_value=100.0,
        coupon_type=CouponType.ZERO,
        coupon_frequency=0,
    )
    sched = generate_schedule(bond)
    assert len(sched) == 1
    assert sched[0].coupon_amount == 0.0
    assert sched[0].total_cash_flow == 100.0


def test_icma_long_front_stub_splits_reference_periods():
    bond = BondTermSheet(
        bond_id="ICMA-LF",
        issue_date=date(2025, 5, 15),
        maturity_date=date(2026, 12, 1),
        face_value=100.0,
        coupon_rate=0.05,
        coupon_frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        stub_type=StubType.LONG_FRONT,
        roll_rule=RollRule.UNADJUSTED,
    )
    sched = generate_schedule(bond)
    # First period: 2025-05-15 to 2025-12-01 (long front stub > 6m)
    # Split across [2024-12-01, 2025-06-01] (182d) and [2025-06-01, 2025-12-01] (183d):
    # 17 / (2 * 182) + 183 / (2 * 183) = 0.046703... + 0.5 = 0.546703...
    expected = (17 / (2 * 182)) + 0.5
    assert sched[0].year_frac == pytest.approx(expected, rel=1e-9)


def test_floating_stepup_and_short_back_stub():
    frn = BondTermSheet(
        bond_id="FRN-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 1, 1),
        face_value=100.0,
        coupon_type=CouponType.FLOATING,
        coupon_frequency=2,
        spread=0.015,
        roll_rule=RollRule.UNADJUSTED,
    )
    frn_sched = generate_schedule(frn, reference_rate=0.04)
    assert frn_sched[0].coupon_rate == pytest.approx(0.055)

    step = BondTermSheet(
        bond_id="STEP-1",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        face_value=100.0,
        coupon_type=CouponType.STEP_UP,
        coupon_rate=0.04,
        coupon_frequency=1,
        step_up_schedule=((date(2026, 1, 1), 0.06),),
        roll_rule=RollRule.UNADJUSTED,
    )
    step_sched = generate_schedule(step)
    assert step_sched[0].coupon_rate == pytest.approx(0.04)
    assert step_sched[1].coupon_rate == pytest.approx(0.06)

    back = BondTermSheet(
        bond_id="BACK-STUB",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2026, 3, 1),
        face_value=100.0,
        coupon_rate=0.05,
        coupon_frequency=2,
        stub_type=StubType.SHORT_BACK,
        roll_rule=RollRule.UNADJUSTED,
    )
    back_sched = generate_schedule(back)
    assert len(back_sched) == 3
    assert back_sched[-1].accrual_start == date(2026, 1, 1)
    assert back_sched[-1].accrual_end == date(2026, 3, 1)
