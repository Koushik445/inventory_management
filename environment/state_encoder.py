"""
environment/state_encoder.py
=============================
Transforms raw environment variables into a discrete, hashable state
representation that can be used as a Q-table key.

Design principles
-----------------
* The encoder is the *only* place where continuous values are discretised,
  making it easy to swap encodings without touching the environment or agent.
* All state components are individually bucketed and then combined into a
  single flat tuple — directly usable as a dict key.
* The encoder also exposes ``state_space_size`` so agents can pre-allocate
  Q-tables without knowing the internals of the state representation.
"""

from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Raw state container (passed from environment → encoder)
# ---------------------------------------------------------------------------

class RawState(NamedTuple):
    """All information the environment exposes each step."""
    inventory_level: int        # Current on-hand inventory
    pending_orders: list[int]   # Units on order, indexed by remaining lead time
    demand_history: list[int]   # Recent realised demand
    time_step: int              # Current time step within episode
    episode_length: int         # Total episode length (for normalisation)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class StateEncoder:
    """
    Converts a RawState into a discrete tuple for Q-table indexing.

    Bucketing strategy
    ------------------
    * Inventory level  → N_inv uniform buckets over [0, max_inventory]
    * Pending orders   → collapsed to total units in pipeline, then bucketed
    * Demand history   → rolling mean bucketed into N_dem levels
    * Time features    → day-of-week (mod 7) and season quarter (0-3)

    Parameters
    ----------
    env_cfg : ConfigNamespace
        The ``environment`` section of the master config.
    n_inventory_buckets : int
        Number of discrete inventory buckets (default 10).
    n_demand_buckets : int
        Number of discrete demand-history buckets (default 5).
    """

    def __init__(
        self,
        env_cfg,
        n_inventory_buckets: int = 10,
        n_demand_buckets: int = 5,
    ) -> None:
        self.max_inventory = env_cfg.max_inventory
        self.n_inventory_buckets = n_inventory_buckets
        self.n_demand_buckets = n_demand_buckets
        self.demand_history_window = env_cfg.state.demand_history_window

        # Max pipeline units = max order × lead_time
        max_order = max(env_cfg.actions.order_quantities)
        self.max_pipeline = max_order * env_cfg.lead_time

        # Max demand mean for bucketing (use 2× config mean as upper bound)
        self.max_demand_mean = env_cfg.demand.mean * 2.0

        # Include flags
        self.include_time_features = env_cfg.state.include_time_features

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, raw: RawState) -> tuple:
        """
        Encode a RawState into a discrete hashable tuple.

        Returns
        -------
        tuple
            All state components as a single flat tuple of integers.
        """
        components: list[int] = []

        # 1. Inventory level bucket
        components.append(self._bucket(
            raw.inventory_level, 0, self.max_inventory, self.n_inventory_buckets
        ))

        # 2. Pipeline (total pending orders) bucket
        total_pipeline = sum(raw.pending_orders)
        components.append(self._bucket(
            total_pipeline, 0, self.max_pipeline, self.n_inventory_buckets
        ))

        # 3. Demand history — rolling mean, bucketed
        if raw.demand_history:
            demand_mean = sum(raw.demand_history[-self.demand_history_window:]) / \
                          len(raw.demand_history[-self.demand_history_window:])
        else:
            demand_mean = 0.0
        components.append(self._bucket(
            demand_mean, 0, self.max_demand_mean, self.n_demand_buckets
        ))

        # 4. Time features
        if self.include_time_features:
            day_of_week = raw.time_step % 7               # 0-6
            season_quarter = (raw.time_step % 365) // 91  # 0-3
            components.append(day_of_week)
            components.append(season_quarter)

        return tuple(components)

    def state_space_size(self) -> int:
        """Upper bound on number of distinct states (for Q-table pre-sizing)."""
        size = self.n_inventory_buckets  # inventory
        size *= self.n_inventory_buckets  # pipeline
        size *= self.n_demand_buckets     # demand mean
        if self.include_time_features:
            size *= 7    # day of week
            size *= 4    # season quarter
        return size

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bucket(value: float, low: float, high: float, n_buckets: int) -> int:
        """Map *value* in [low, high] to integer bucket index in [0, n_buckets-1]."""
        if high <= low:
            return 0
        fraction = (value - low) / (high - low)
        idx = int(math.floor(fraction * n_buckets))
        return max(0, min(n_buckets - 1, idx))
