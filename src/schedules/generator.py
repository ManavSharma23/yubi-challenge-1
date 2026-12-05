"""Deterministic cash-flow schedule generator with LRU memoization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import List, Tuple

from src.conventions.calendars import add_months, adjust_date, get_calendar, is_end_of_month
from src.conventions.day_count import year_fraction
from src.models.term_sheet import BondTermSheet, CouponType, StubType


@dataclass(frozen=True)
class CashFlowPeriod:
    """Single accrual and payment period in a bond's cash-flow schedule."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    year_frac: float
    coupon_rate: float
    notional_start: float
    principal_redemption: float
    coupon_amount: float
    total_cash_flow: float
    icma_sub_periods: Tuple[Tuple[date, date, date, date], ...] = ()


def _build_unadjusted_dates(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    stub_type: StubType,
) -> List[date]:
    """Generate unadjusted accrual boundary dates from issue_date to maturity_date."""
    if frequency <= 0:
        return [issue_date, maturity_date]

    months_step = 12 // frequency
    preserve_eom = is_end_of_month(maturity_date)

    # Backward generation from maturity (standard for FRONT stubs and NONE)
    if stub_type in (StubType.NONE, StubType.SHORT_FRONT, StubType.LONG_FRONT):
        dates: List[date] = [maturity_date]
        cur = maturity_date
        k = 1
        while True:
            prev = add_months(maturity_date, -k * months_step, preserve_eom=preserve_eom)
            if prev <= issue_date:
                break
            dates.append(prev)
            cur = prev
            k += 1
        dates.reverse()
        if dates[0] > issue_date:
            if stub_type == StubType.LONG_FRONT and len(dates) >= 2:
                # Merge the short front stub into the first regular period
                dates[0] = issue_date
            else:
                dates.insert(0, issue_date)
        return dates

    # Forward generation from issue_date (for BACK stubs)
    preserve_eom_fwd = is_end_of_month(issue_date)
    dates = [issue_date]
    k = 1
    while True:
        nxt = add_months(issue_date, k * months_step, preserve_eom=preserve_eom_fwd)
        if nxt >= maturity_date:
            break
        dates.append(nxt)
        k += 1
    if dates[-1] < maturity_date:
        if stub_type == StubType.LONG_BACK and len(dates) >= 2:
            dates[-1] = maturity_date
        else:
            dates.append(maturity_date)
    return dates


def _effective_coupon_rate(
    term_sheet: BondTermSheet,
    period_start: date,
    reference_rate: float,
) -> float:
    """Determine the annualized coupon rate for a given accrual period."""
    if term_sheet.coupon_type == CouponType.ZERO:
        return 0.0
    if term_sheet.coupon_type == CouponType.FLOATING:
        return max(0.0, reference_rate + term_sheet.spread)
    if term_sheet.coupon_type == CouponType.STEP_UP and term_sheet.step_up_schedule:
        rate = term_sheet.coupon_rate
        for step_date, step_rate in sorted(term_sheet.step_up_schedule, key=lambda x: x[0]):
            if period_start >= step_date:
                rate = step_rate
        return rate
    return term_sheet.coupon_rate


@lru_cache(maxsize=4096)
def generate_schedule(
    term_sheet: BondTermSheet,
    reference_rate: float = 0.04,
) -> Tuple[CashFlowPeriod, ...]:
    """Generate an immutable, LRU-cached cash-flow schedule for ``term_sheet``."""
    calendar = get_calendar(term_sheet.calendar_name)
    unadj_dates = _build_unadjusted_dates(
        term_sheet.issue_date,
        term_sheet.maturity_date,
        term_sheet.coupon_frequency,
        term_sheet.stub_type,
    )

    n_periods = len(unadj_dates) - 1
    remaining_notional = term_sheet.face_value
    amort_amount = term_sheet.face_value * term_sheet.amortization_pct
    periods: List[CashFlowPeriod] = []

    for idx in range(n_periods):
        accrual_start = unadj_dates[idx]
        accrual_end = unadj_dates[idx + 1]
        payment_date = adjust_date(accrual_end, term_sheet.roll_rule, calendar)

        freq = max(term_sheet.coupon_frequency, 1)
        months_step = 12 // freq
        icma_subs: List[Tuple[date, date, date, date]] = []
        if term_sheet.day_count.value == "ACT/ACT ICMA" and term_sheet.coupon_frequency > 0:
            # ICMA splits long stubs into notional regular periods
            if term_sheet.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
                tau = 0.0
                cur_s = accrual_start
                while cur_s < accrual_end:
                    cur_e = add_months(cur_s, months_step, preserve_eom=is_end_of_month(accrual_start))
                    sub_e = min(cur_e, accrual_end)
                    icma_subs.append((cur_s, sub_e, cur_s, cur_e))
                    tau += year_fraction(
                        cur_s, sub_e, term_sheet.day_count,
                        ref_start=cur_s, ref_end=cur_e, frequency=freq,
                    )
                    cur_s = cur_e
            else:
                tau = 0.0
                cur_e = accrual_end
                while cur_e > accrual_start:
                    cur_s = add_months(cur_e, -months_step, preserve_eom=is_end_of_month(accrual_end))
                    sub_s = max(cur_s, accrual_start)
                    icma_subs.append((sub_s, cur_e, cur_s, cur_e))
                    tau += year_fraction(
                        sub_s, cur_e, term_sheet.day_count,
                        ref_start=cur_s, ref_end=cur_e, frequency=freq,
                    )
                    cur_e = cur_s
                icma_subs.reverse()
        else:
            tau = year_fraction(
                accrual_start,
                accrual_end,
                term_sheet.day_count,
                ref_start=accrual_start,
                ref_end=accrual_end,
                frequency=freq,
                is_maturity=(idx == n_periods - 1),
            )
        rate = _effective_coupon_rate(term_sheet, accrual_start, reference_rate)
        coupon_amt = remaining_notional * rate * tau

        is_last = idx == n_periods - 1
        if is_last:
            redemption = remaining_notional
        else:
            redemption = min(remaining_notional, amort_amount)

        total_cf = coupon_amt + redemption
        periods.append(
            CashFlowPeriod(
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=payment_date,
                year_frac=tau,
                coupon_rate=rate,
                notional_start=remaining_notional,
                principal_redemption=redemption,
                coupon_amount=coupon_amt,
                total_cash_flow=total_cf,
                icma_sub_periods=tuple(icma_subs),
            )
        )
        remaining_notional = max(0.0, remaining_notional - redemption)

    return tuple(periods)
