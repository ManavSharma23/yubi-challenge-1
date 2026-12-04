"""Unit tests for deterministic price elasticity of demand and clearing price."""

import pytest

from src.elasticity.demand import evaluate_elasticity
from src.models.errors import ElasticityParameterError
from src.models.market import ElasticityParams


def test_elasticity_demand_and_clearing_price():
    params = ElasticityParams(p0=100.0, q0=1000.0, target_qty=1200.0, epsilon=1.5)
    # At P = P0, demanded_quantity == Q0
    res_at_p0 = evaluate_elasticity(100.0, params, modified_duration=4.0, ytm=0.05)
    assert res_at_p0["demanded_quantity"] == pytest.approx(1000.0)
    assert res_at_p0["yield_elasticity"] == pytest.approx(-1.5 * 4.0 * 0.05)

    # Higher price -> lower demanded quantity (downward-sloping demand)
    res_high = evaluate_elasticity(105.0, params)
    assert res_high["demanded_quantity"] < 1000.0

    # Clearing price for target_qty > q0 must be < p0
    assert res_high["clearing_price"] < 100.0


def test_invalid_elasticity_parameters_raise():
    with pytest.raises(ElasticityParameterError):
        ElasticityParams(p0=100.0, q0=1000.0, target_qty=1000.0, epsilon=0.0)

    with pytest.raises(ElasticityParameterError):
        evaluate_elasticity(-10.0, ElasticityParams())
