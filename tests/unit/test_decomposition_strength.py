"""Tests for seasonal and trend strength on constant and normal series (#489)."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.decomposition import TimeSeriesDecomposer


@pytest.mark.parametrize("method", ["STL", "classical"])
@pytest.mark.parametrize(
    "series",
    [
        np.full(48, 100.0),
        pd.Series(np.full(48, 100.0)),
    ],
)
def test_constant_series_strength_is_zero(method, series):
    decomposer = TimeSeriesDecomposer(method=method)

    assert decomposer.get_seasonal_strength(series, period=12) == 0.0
    assert decomposer.get_trend_strength(series, period=12) == 0.0


@pytest.mark.parametrize("method", ["STL", "classical"])
def test_strongly_seasonal_series_keeps_high_seasonal_strength(method):
    t = np.arange(96)
    series = 50.0 + 10.0 * np.sin(2 * np.pi * t / 12)
    decomposer = TimeSeriesDecomposer(method=method)

    assert decomposer.get_seasonal_strength(series, period=12) > 0.9


@pytest.mark.parametrize("method", ["STL", "classical"])
def test_strong_trend_series_keeps_high_trend_strength(method):
    rng = np.random.default_rng(42)
    t = np.arange(96)
    series = 100.0 + 2.0 * t + rng.normal(0, 0.5, size=len(t))
    decomposer = TimeSeriesDecomposer(method=method)

    assert decomposer.get_trend_strength(series, period=12) > 0.9
