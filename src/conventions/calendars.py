"""Holiday calendars, business-day roll adjustments, and exact calendar month math."""

from __future__ import annotations

import calendar as py_calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from typing import Dict, FrozenSet

from src.models.errors import UnsupportedConventionError
from src.models.term_sheet import RollRule


@lru_cache(maxsize=256)
def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using the Anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-indexed) occurrence of ``weekday`` (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of ``weekday`` (0=Mon..6=Sun) in month."""
    _, last_day = py_calendar.monthrange(year, month)
    last = date(year, month, last_day)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed_us(d: date) -> date:
    """US federal holiday observation rule: Sat -> Fri, Sun -> Mon."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable holiday calendar with dynamic multi-year rule evaluation."""

    name: str
    holidays: FrozenSet[date] = field(default_factory=frozenset)
    fixed_holidays: FrozenSet[tuple[int, int]] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        """Return True if ``d`` is a weekday (Mon-Fri) and not a holiday."""
        if d.weekday() >= 5:
            return False
        if (d.month, d.day) in self.fixed_holidays or d in self.holidays:
            return False
        y = d.year
        if self.name == "TARGET2":
            easter = _easter_sunday(y)
            if d in (easter - timedelta(days=2), easter + timedelta(days=1)):
                return False
        elif self.name == "US_GOVT":
            us_dynamic = {
                _observed_us(date(y, 1, 1)),
                _nth_weekday(y, 1, 0, 3),   # MLK Day
                _nth_weekday(y, 2, 0, 3),   # Presidents Day
                _last_weekday(y, 5, 0),     # Memorial Day
                _observed_us(date(y, 6, 19)),
                _observed_us(date(y, 7, 4)),
                _nth_weekday(y, 9, 0, 1),   # Labor Day
                _nth_weekday(y, 10, 0, 2),  # Columbus Day
                _observed_us(date(y, 11, 11)),
                _nth_weekday(y, 11, 3, 4),  # Thanksgiving
                _observed_us(date(y, 12, 25)),
            }
            if d in us_dynamic:
                return False
        return True


_CALENDAR_REGISTRY: Dict[str, HolidayCalendar] = {
    "DEFAULT": HolidayCalendar(name="DEFAULT", holidays=frozenset()),
    "TARGET2": HolidayCalendar(
        name="TARGET2",
        fixed_holidays=frozenset({(1, 1), (5, 1), (12, 25), (12, 26)}),
        holidays=frozenset(
            {
                date(2025, 4, 18),
                date(2025, 4, 21),
                date(2026, 4, 3),
                date(2026, 4, 6),
            }
        ),
    ),
    "US_GOVT": HolidayCalendar(
        name="US_GOVT",
        fixed_holidays=frozenset({(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)}),
        holidays=frozenset(
            {
                date(2025, 1, 20),
                date(2025, 2, 17),
                date(2025, 5, 26),
                date(2025, 9, 1),
                date(2025, 10, 13),
                date(2025, 11, 27),
                date(2026, 1, 19),
                date(2026, 2, 16),
                date(2026, 5, 25),
                date(2026, 7, 3),
                date(2026, 9, 7),
                date(2026, 10, 12),
                date(2026, 11, 26),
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
