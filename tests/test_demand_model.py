"""
tests/test_demand_model.py
===========================
Unit tests for all demand generators.
"""

import numpy as np
import pytest

from environment.demand_model import (
    PoissonDemand,
    NormalDemand,
    UniformDemand,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


class TestPoissonDemand:
    def test_returns_non_negative(self, rng):
        model = PoissonDemand(mean=20.0, rng=rng)
        samples = [model.sample(t) for t in range(200)]
        assert all(s >= 0 for s in samples)

    def test_mean_close_to_lambda(self, rng):
        model = PoissonDemand(mean=20.0, rng=rng)
        samples = [model.sample(0) for _ in range(5000)]
        assert abs(np.mean(samples) - 20.0) < 1.0

    def test_seasonality_modulates_mean(self, rng):
        model = PoissonDemand(
            mean=20.0, rng=rng,
            seasonality_amplitude=0.5, seasonality_period=100
        )
        # At t=25 (quarter period) sin=1 → mean=30; t=75 sin=-1 → mean=10
        high = np.mean([model.sample(25) for _ in range(1000)])
        low  = np.mean([model.sample(75) for _ in range(1000)])
        assert high > low


class TestNormalDemand:
    def test_returns_non_negative(self, rng):
        model = NormalDemand(mean=20.0, std=5.0, rng=rng)
        samples = [model.sample(t) for t in range(500)]
        assert all(s >= 0 for s in samples)

    def test_mean_approximate(self, rng):
        model = NormalDemand(mean=50.0, std=5.0, rng=rng)
        samples = [model.sample(0) for _ in range(5000)]
        assert abs(np.mean(samples) - 50.0) < 2.0


class TestUniformDemand:
    def test_within_bounds(self, rng):
        model = UniformDemand(min_demand=5, max_demand=30, rng=rng)
        samples = [model.sample() for _ in range(1000)]
        assert all(5 <= s <= 30 for s in samples)

    def test_uniform_distribution(self, rng):
        model = UniformDemand(min_demand=0, max_demand=9, rng=rng)
        samples = [model.sample() for _ in range(10_000)]
        for v in range(10):
            assert 500 < samples.count(v) < 1500, f"Value {v} appears {samples.count(v)} times"
