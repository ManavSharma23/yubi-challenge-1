"""Immutable bond term-sheet models and fixed-income convention enums."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
import math
from typing import Tuple

from src.models.errors import InvalidDateRangeError, ValidationError


class DayCount(str, Enum):
    """Supported day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360 US"
    THIRTY_360_ISDA = "30/360 ISDA"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


class RollRule(str, Enum):
    """Business-day date adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED FOLLOWING"
    PRECEDING = "PRECEDING"


class CouponType(str, Enum):
    """Supported bond coupon structures."""

    FIXED = "FIXED"
    ZERO = "ZERO"
    FLOATING = "FLOATING"
    STEP_UP = "STEP_UP"


class StubType(str, Enum):
    """Coupon schedule stub placement conventions."""

    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


@dataclass(frozen=True)
class BondTermSheet:
    """Immutable specification of a fixed-income bond instrument.

    All dates use exact ``datetime.date`` objects. Frozen immutability
    guarantees thread-safety and hashability for schedule memoization.
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    face_value: float = 100.0
    coupon_rate: float = 0.0
    coupon_frequency: int = 2  # 1=Annual, 2=Semi-Annual, 4=Quarterly, 0=Zero-Coupon
    day_count: DayCount = DayCount.ACT_365F
    roll_rule: RollRule = RollRule.MODIFIED_FOLLOWING
    coupon_type: CouponType = CouponType.FIXED
    stub_type: StubType = StubType.SHORT_FRONT
    calendar_name: str = "DEFAULT"
    amortization_pct: float = 0.0  # Fraction of initial face redeemed per coupon period
    spread: float = 0.0  # Floating-rate spread (in decimal, e.g., 0.015 = 150 bps)
    step_up_schedule: Tuple[Tuple[date, float], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.bond_id or not self.bond_id.strip():
            raise ValidationError("bond_id must be a non-empty string")
        if self.maturity_date <= self.issue_date:
            raise InvalidDateRangeError(
                f"maturity_date ({self.maturity_date}) must be strictly after "
                f"issue_date ({self.issue_date}) for bond {self.bond_id}"
            )
        if not math.isfinite(self.face_value) or self.face_value <= 0.0:
            raise ValidationError(
                f"face_value must be finite and strictly positive, got {self.face_value}"
            )
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0.0:
            raise ValidationError(
                f"coupon_rate must be finite and non-negative, got {self.coupon_rate}"
            )
        if self.coupon_type == CouponType.ZERO:
            if self.coupon_frequency != 0:
                object.__setattr__(self, "coupon_frequency", 0)
        elif self.coupon_frequency not in (1, 2, 4, 12):
            raise ValidationError(
                f"coupon_frequency must be one of (1, 2, 4, 12) for non-zero coupons, got {self.coupon_frequency}"
            )
        if not math.isfinite(self.amortization_pct) or not (0.0 <= self.amortization_pct <= 1.0):
            raise ValidationError(
                f"amortization_pct must be in [0.0, 1.0], got {self.amortization_pct}"
            )
        if not math.isfinite(self.spread):
            raise ValidationError(f"spread must be finite, got {self.spread}")
        seen_step_dates = set()
        for step_date, step_rate in self.step_up_schedule:
            if step_date in seen_step_dates:
                raise ValidationError(f"Duplicate step_up_schedule date: {step_date}")
            seen_step_dates.add(step_date)
            if not (self.issue_date < step_date < self.maturity_date):
                raise InvalidDateRangeError(
                    f"step_up_schedule date {step_date} must be strictly between "
                    f"issue_date ({self.issue_date}) and maturity_date ({self.maturity_date})"
                )
            if not math.isfinite(step_rate) or step_rate < 0.0:
                raise ValidationError(
                    f"step_up_schedule rate on {step_date} must be finite and >= 0, got {step_rate}"
                )
