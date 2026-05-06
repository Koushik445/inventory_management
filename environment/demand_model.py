"""
environment/demand_model.py
============================
Pluggable stochastic demand generators for the inventory simulation.

Supported distributions
-----------------------
* Poisson        — classic inventory-theory choice (count data, λ-parameterised)
* Normal         — continuous approximation for high-volume items
* Uniform        — bounded uncertainty baseline
* Seasonal       — any base distribution modulated by a sinusoidal cycle

All generators expose the same interface:
    sample(t: int) -> int   (t = current time step, for seasonality)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class DemandModel(ABC):
    """Abstract base for all demand generators."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    @abstractmethod
    def sample(self, t: int = 0) -> int:
        """Return non-negative integer demand for time step *t*."""

    def reset(self) -> None:  # noqa: B027  (intentionally empty)
        """Reset any internal state (override if stateful)."""


# ---------------------------------------------------------------------------
# Concrete demand models
# ---------------------------------------------------------------------------

class PoissonDemand(DemandModel):
    """
    Poisson-distributed demand — the textbook choice for discrete item counts.

    λ is optionally modulated by a seasonal factor so that the effective
    mean follows  λ_eff(t) = λ · (1 + A · sin(2π t / T)).
    """

    def __init__(
        self,
        mean: float,
        rng: np.random.Generator,
        seasonality_amplitude: float = 0.0,
        seasonality_period: int = 90,
    ) -> None:
        super().__init__(rng)
        self.base_mean = mean
        self.amplitude = seasonality_amplitude
        self.period = seasonality_period

    def _effective_mean(self, t: int) -> float:
        seasonal_factor = 1.0 + self.amplitude * math.sin(
            2 * math.pi * t / self.period
        )
        return max(0.0, self.base_mean * seasonal_factor)

    def sample(self, t: int = 0) -> int:
        return int(self.rng.poisson(self._effective_mean(t)))


class NormalDemand(DemandModel):
    """
    Normal-distributed demand, clipped to [0, ∞).

    Useful for high-volume items where the CLT justifies Gaussian assumptions.
    """

    def __init__(
        self,
        mean: float,
        std: float,
        rng: np.random.Generator,
        seasonality_amplitude: float = 0.0,
        seasonality_period: int = 90,
    ) -> None:
        super().__init__(rng)
        self.base_mean = mean
        self.std = std
        self.amplitude = seasonality_amplitude
        self.period = seasonality_period

    def _effective_mean(self, t: int) -> float:
        seasonal_factor = 1.0 + self.amplitude * math.sin(
            2 * math.pi * t / self.period
        )
        return max(0.0, self.base_mean * seasonal_factor)

    def sample(self, t: int = 0) -> int:
        raw = self.rng.normal(self._effective_mean(t), self.std)
        return max(0, int(round(raw)))


class UniformDemand(DemandModel):
    """Uniformly-distributed demand in [min_demand, max_demand]."""

    def __init__(
        self, min_demand: int, max_demand: int, rng: np.random.Generator
    ) -> None:
        super().__init__(rng)
        self.min_demand = min_demand
        self.max_demand = max_demand

    def sample(self, t: int = 0) -> int:  # noqa: ARG002
        return int(self.rng.integers(self.min_demand, self.max_demand + 1))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_demand_model(demand_cfg, rng: np.random.Generator) -> DemandModel:
    """
    Instantiate the correct DemandModel from a config namespace.

    Parameters
    ----------
    demand_cfg : ConfigNamespace
        The ``environment.demand`` section of the master config.
    rng : numpy Generator
        Shared random number generator for reproducibility.
    """
    dist = demand_cfg.distribution.lower()
    amp = demand_cfg.seasonality.amplitude if demand_cfg.seasonality.enabled else 0.0
    period = demand_cfg.seasonality.period

    if dist == "poisson":
        return PoissonDemand(
            mean=demand_cfg.mean,
            rng=rng,
            seasonality_amplitude=amp,
            seasonality_period=period,
        )
    elif dist == "normal":
        return NormalDemand(
            mean=demand_cfg.mean,
            std=demand_cfg.std,
            rng=rng,
            seasonality_amplitude=amp,
            seasonality_period=period,
        )
    elif dist == "uniform":
        return UniformDemand(
            min_demand=demand_cfg.min,
            max_demand=demand_cfg.max,
            rng=rng,
        )
    else:
        raise ValueError(
            f"Unknown demand distribution '{dist}'. "
            "Choose from: poisson, normal, uniform."
        )
