"""Holiday calendars, business-day roll adjustments, and exact calendar month math."""

from __future__ import annotations

import calendar as py_calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, FrozenSet

from src.models.errors import UnsupportedConventionError
from src.models.term_sheet import RollRule


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable holiday calendar for business-day checks and date rolling."""

    name: str
    holidays: FrozenSet[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        """Return True if ``d`` is a weekday (Mon-Fri) and not a holiday."""
        return d.weekday() < 5 and d not in self.holidays


_CALENDAR_REGISTRY: Dict[str, HolidayCalendar] = {
    "DEFAULT": HolidayCalendar(name="DEFAULT", holidays=frozenset()),
    "TARGET2": HolidayCalendar(
        name="TARGET2",
        holidays=frozenset(
            {
                date(2025, 1, 1),
                date(2025, 4, 18),
                date(2025, 4, 21),
                date(2025, 5, 1),
                date(2025, 12, 25),
                date(2025, 12, 26),
                date(2026, 1, 1),
                date(2026, 4, 3),
                date(2026, 4, 6),
                date(2026, 5, 1),
                date(2026, 12, 25),
                date(2026, 12, 26),
            }
        ),
    ),
    "US_GOVT": HolidayCalendar(
        name="US_GOVT",
        holidays=frozenset(
            {
                date(2025, 1, 1),
                date(2025, 1, 20),
                date(2025, 2, 17),
                date(2025, 5, 26),
                date(2025, 6, 19),
                date(2025, 7, 4),
                date(2025, 9, 1),
                date(2025, 10, 13),
                date(2025, 11, 11),
                date(2025, 11, 27),
                date(2025, 12, 25),
                date(2026, 1, 1),
                date(2026, 1, 19),
                date(2026, 2, 16),
                date(2026, 5, 25),
                date(2026, 6, 19),
                date(2026, 7, 3),
                date(2026, 9, 7),
                date(2026, 10, 12),
                date(2026, 11, 11),
                date(2026, 11, 26),
                date(2026, 12, 25),
            }
        ),
    ),
}


@lru_cache(maxsize=64)
def get_calendar(name: str) -> HolidayCalendar:
    """Return a cached HolidayCalendar by name (case-insensitive)."""
    key = name.upper().strip()
    if key in _CALENDAR_REGISTRY:
        return _CALENDAR_REGISTRY[key]
    raise UnsupportedConventionError(f"Unsupported holiday calendar: {name}")


def is_end_of_month(d: date) -> bool:
    """Return True if ``d`` is the last calendar day of its month."""
    _, last_day = py_calendar.monthrange(d.year, d.month)
    return d.day == last_day


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add ``months`` (positive or negative) to ``d`` with exact EOM clamping."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    _, last_day = py_calendar.monthrange(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = last_day
    else:
        target_day = min(d.day, last_day)
    return date(target_year, target_month, target_day)


def adjust_date(d: date, roll_rule: RollRule, calendar: HolidayCalendar) -> date:
    """Adjust ``d`` to a business day according to ``roll_rule`` and ``calendar``."""
    if roll_rule == RollRule.UNADJUSTED:
        return d

    if roll_rule == RollRule.FOLLOWING:
        cur = d
        while not calendar.is_business_day(cur):
            cur += timedelta(days=1)
        return cur

    if roll_rule == RollRule.PRECEDING:
        cur = d
        while not calendar.is_business_day(cur):
            cur -= timedelta(days=1)
        return cur

    if roll_rule == RollRule.MODIFIED_FOLLOWING:
        cur = d
        while not calendar.is_business_day(cur):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not calendar.is_business_day(cur):
                cur -= timedelta(days=1)
        return cur

    raise UnsupportedConventionError(f"Unsupported roll rule: {roll_rule}")
