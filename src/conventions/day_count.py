"""Exact day-count year-fraction functions using datetime.date arithmetic."""

from __future__ import annotations

import calendar as py_calendar
from datetime import date
from typing import Optional

from src.models.errors import InvalidDateRangeError, UnsupportedConventionError
from src.models.term_sheet import DayCount


def _act_act_isda(d1: date, d2: date) -> float:
    """Exact Actual/Actual ISDA year fraction splitting across leap/non-leap years."""
    if d1 == d2:
        return 0.0
    if d1.year == d2.year:
        denom = 366.0 if py_calendar.isleap(d1.year) else 365.0
        return (d2 - d1).days / denom

    # First partial year: d1 to Jan 1 of (d1.year + 1)
    start_next_year = date(d1.year + 1, 1, 1)
    denom_start = 366.0 if py_calendar.isleap(d1.year) else 365.0
    frac = (start_next_year - d1).days / denom_start

    # Full intermediate years
    frac += float(d2.year - d1.year - 1)

    # Final partial year: Jan 1 of d2.year to d2
    start_end_year = date(d2.year, 1, 1)
    denom_end = 366.0 if py_calendar.isleap(d2.year) else 365.0
    frac += (d2 - start_end_year).days / denom_end
    return frac


def year_fraction(
    d1: date,
    d2: date,
    basis: DayCount,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
) -> float:
    """Compute exact year fraction tau between ``d1`` and ``d2`` under ``basis``."""
    if d2 < d1:
        raise InvalidDateRangeError(f"End date {d2} precedes start date {d1}")
    if d1 == d2:
        return 0.0

    if basis == DayCount.ACT_360:
        return (d2 - d1).days / 360.0

    if basis == DayCount.ACT_365F:
        return (d2 - d1).days / 365.0

    if basis == DayCount.THIRTY_360_US:
        y1, m1, day1 = d1.year, d1.month, d1.day
        y2, m2, day2 = d2.year, d2.month, d2.day
        if day1 == 31:
            day1 = 30
        if day2 == 31 and day1 >= 30:
            day2 = 30
        return (360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)) / 360.0

    if basis == DayCount.THIRTY_360_ISDA:
        y1, m1, day1 = d1.year, d1.month, min(d1.day, 30)
        y2, m2, day2 = d2.year, d2.month, min(d2.day, 30)
        return (360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)) / 360.0

    if basis == DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)

    if basis == DayCount.ACT_ACT_ICMA:
        if ref_start is not None and ref_end is not None and ref_end > ref_start and frequency > 0:
            return (d2 - d1).days / (frequency * (ref_end - ref_start).days)
        return _act_act_isda(d1, d2)

    raise UnsupportedConventionError(f"Unsupported day-count basis: {basis}")
