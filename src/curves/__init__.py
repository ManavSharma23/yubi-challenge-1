"""Yield curve construction and vectorized discount-factor interpolation."""

from src.curves.interpolator import YieldCurve, build_curve

__all__ = ["YieldCurve", "build_curve"]
