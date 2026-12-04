"""Typed domain validation and solver exceptions for the bond pricing engine."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondEngineError):
    """Raised when input term-sheet or market data fails domain validation."""


class InvalidDateRangeError(ValidationError):
    """Raised when maturity/end date precedes issue/start date or settlement is invalid."""


class UnsupportedConventionError(ValidationError):
    """Raised when an unknown day-count, roll rule, or coupon convention is encountered."""


class NonFiniteMarketDataError(ValidationError):
    """Raised when curve tenors, zero rates, or discount factors contain NaN/Inf or invalid values."""


class SolverConvergenceError(BondEngineError):
    """Raised when a numerical root-finder (YTM / Z-spread) fails to bracket or converge."""


class ElasticityParameterError(ValidationError):
    """Raised when price elasticity parameters violate strict positivity or domain bounds."""
