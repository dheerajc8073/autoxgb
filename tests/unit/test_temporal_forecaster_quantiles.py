"""Tests for TemporalForecaster quantile validation (#488)."""

import pytest

from autoxgb.temporal.forecasting import TemporalForecaster


@pytest.mark.parametrize(
    "quantiles",
    [
        [],
        (),
        [0.5],
        [0.1, 0.5, 0.9],
        [0.1, 1.5],
        [-0.1, 0.9],
        [0.0, 0.9],
        [0.1, 1.0],
        [0.9, 0.1],
        [0.5, 0.5],
        [True, 0.9],
        [0.1, False],
        ["0.1", 0.9],
        [float("nan"), 0.9],
        [0.1, float("inf")],
        0.5,
        {0.1, 0.9},
    ],
)
def test_invalid_quantiles_raise_value_error(quantiles):
    with pytest.raises(ValueError, match="quantiles"):
        TemporalForecaster(quantiles=quantiles)


def test_valid_quantiles_tuple_and_default_construct():
    default_forecaster = TemporalForecaster()
    tuple_forecaster = TemporalForecaster(quantiles=(0.1, 0.9))

    assert default_forecaster.quantiles == [0.025, 0.975]
    assert tuple_forecaster.quantiles == (0.1, 0.9)
