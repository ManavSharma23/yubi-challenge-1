"""Unit and edge-case tests for day-count conventions and calendar roll rules."""

from datetime import date
import pytest

from src.conventions.calendars import add_months, adjust_date, get_calendar
from src.conventions.day_count import year_fraction
from src.models.errors import InvalidDateRangeError, UnsupportedConventionError
from src.models.term_sheet import DayCount, RollRule


def test_act_360_and_act_365f():
    d1 = date(2024, 1, 1)
    d2 = date(2024, 7, 1)  # 2024 is leap year: 31+29+31+30+31+30 = 182 days
    assert year_fraction(d1, d2, DayCount.ACT_360) == pytest.approx(182 / 360.0)
    assert year_fraction(d1, d2, DayCount.ACT_365F) == pytest.approx(182 / 365.0)


def test_30_360_us_eom_clamping():
    # D1 = 31 -> 30, D2 = 31 and D1 >= 30 -> D2 = 30
    d1 = date(2025, 1, 31)
    d2 = date(2025, 3, 31)
    assert year_fraction(d1, d2, DayCount.THIRTY_360_US) == pytest.approx(60 / 360.0)

    # D1 = 30, D2 = 31 -> D2 = 30
    d3 = date(2025, 4, 30)
    d4 = date(2025, 5, 31)
    assert year_fraction(d3, d4, DayCount.THIRTY_360_US) == pytest.approx(30 / 360.0)


def test_act_act_isda_leap_year_split():
    # Spans 2024 (leap: 366) and 2025 (non-leap: 365)
    d1 = date(2024, 7, 1)
    d2 = date(2025, 7, 1)
    expected = (184 / 366.0) + (181 / 365.0)
    assert year_fraction(d1, d2, DayCount.ACT_ACT_ISDA) == pytest.approx(expected, rel=1e-12)


def test_inverted_dates_raise():
    with pytest.raises(InvalidDateRangeError):
        year_fraction(date(2025, 5, 1), date(2025, 4, 1), DayCount.ACT_365F)


def test_modified_following_month_boundary_reversal():
    cal = get_calendar("DEFAULT")
    # 2026-05-31 is Sunday; Following is 2026-06-01 (next month), so Modified Following
    # must roll backward to Friday 2026-05-29.
    d = date(2026, 5, 31)
    assert adjust_date(d, RollRule.FOLLOWING, cal) == date(2026, 6, 1)
    assert adjust_date(d, RollRule.MODIFIED_FOLLOWING, cal) == date(2026, 5, 29)
    assert adjust_date(d, RollRule.PRECEDING, cal) == date(2026, 5, 29)


def test_add_months_eom_clamping():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)  # Leap year
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)  # Non-leap year
    assert add_months(date(2025, 2, 28), 1, preserve_eom=True) == date(2025, 3, 31)


def test_30_360_february_eom_and_unknown_calendar():
    # 30/360 US: Feb 28 (non-leap) to Feb 29 (leap) -> both EOM, both clamp to 30
    assert year_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCount.THIRTY_360_US) == pytest.approx(1.0)
    # 30/360 ISDA: Feb 28 to Mar 31 -> both clamp to 30
    assert year_fraction(date(2025, 2, 28), date(2025, 3, 31), DayCount.THIRTY_360_ISDA) == pytest.approx(30 / 360.0)
    with pytest.raises(UnsupportedConventionError):
        get_calendar("UNKNOWN_CAL")
