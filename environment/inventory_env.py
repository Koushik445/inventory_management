"""
environment/inventory_env.py
=============================
Gymnasium-compatible single-echelon inventory management environment.

Problem formulation
-------------------
At each time step t the agent observes the current state s_t and selects an
order quantity a_t from a discrete action set.  After a stochastic lead time
the order arrives; meanwhile, random demand is realised and the agent receives
a reward r_t reflecting revenues, holding costs, shortage penalties, and
ordering costs.

State space
-----------
    s_t = (inventory_level, pipeline_stock, demand_history_mean, [time_features])
    All components are discretised via StateEncoder for Q-table compatibility.

Action space
------------
    A discrete set of order quantities, e.g. {0, 10, 20, 30, 40, 50}.

Reward function
---------------
    r_t = revenue(units_sold)
        - holding_cost(on_hand_after_demand)
        - shortage_cost(unmet_demand)
        - ordering_cost_fixed  · 1[a_t > 0]
        - ordering_cost_variable · a_t

References
----------
    Arrow, Harris & Marschak (1951); Bellman (1957); Sutton & Barto (2018).
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np

from .demand_model import DemandModel, build_demand_model
from .state_encoder import RawState, StateEncoder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Episode-level metrics container
# ---------------------------------------------------------------------------

class EpisodeMetrics:
    """Accumulates per-step metrics over a single episode."""

    def __init__(self) -> None:
        self.total_reward: float = 0.0
        self.total_revenue: float = 0.0
        self.total_holding_cost: float = 0.0
        self.total_shortage_cost: float = 0.0
        self.total_ordering_cost: float = 0.0
        self.total_units_sold: int = 0
        self.total_lost_sales: int = 0
        self.n_orders_placed: int = 0
        self.service_level_history: list[float] = []   # fill rate per step

    def update(
        self,
        reward: float,
        revenue: float,
        holding_cost: float,
        shortage_cost: float,
        ordering_cost: float,
        units_sold: int,
        lost_sales: int,
        order_placed: bool,
        demand: int,
    ) -> None:
        self.total_reward += reward
        self.total_revenue += revenue
        self.total_holding_cost += holding_cost
        self.total_shortage_cost += shortage_cost
        self.total_ordering_cost += ordering_cost
        self.total_units_sold += units_sold
        self.total_lost_sales += lost_sales
        if order_placed:
            self.n_orders_placed += 1
        fill_rate = units_sold / demand if demand > 0 else 1.0
        self.service_level_history.append(fill_rate)

    @property
    def avg_service_level(self) -> float:
        if not self.service_level_history:
            return 1.0
        return float(np.mean(self.service_level_history))

    def summary(self) -> dict:
        return {
            "total_reward": self.total_reward,
            "total_revenue": self.total_revenue,
            "total_holding_cost": self.total_holding_cost,
            "total_shortage_cost": self.total_shortage_cost,
            "total_ordering_cost": self.total_ordering_cost,
            "total_units_sold": self.total_units_sold,
            "total_lost_sales": self.total_lost_sales,
            "n_orders_placed": self.n_orders_placed,
            "avg_service_level": self.avg_service_level,
        }


# ---------------------------------------------------------------------------
# Inventory Environment
# ---------------------------------------------------------------------------

class InventoryEnv:
    """
    Single-echelon stochastic inventory environment.

    Follows the Gymnasium step / reset API (without requiring gymnasium as a
    dependency) so it can be wrapped as a proper gym.Env in Phase 2.

    Parameters
    ----------
    cfg : ConfigNamespace
        Full project configuration (only ``environment`` sub-tree is used).
    seed : int, optional
        RNG seed for reproducibility.
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, cfg, seed: int | None = None) -> None:
        self.cfg = cfg.environment
        self.cost_cfg = self.cfg.costs
        self.action_quantities: list[int] = list(self.cfg.actions.order_quantities)
        self.n_actions: int = len(self.action_quantities)
        self.episode_length: int = self.cfg.episode_length

        # RNG
        seed = seed if seed is not None else cfg.project.seed
        self.rng = np.random.default_rng(seed)

        # Sub-modules
        self.demand_model: DemandModel = build_demand_model(
            self.cfg.demand, self.rng
        )
        self.encoder = StateEncoder(self.cfg)

        # Episode state (initialised in reset())
        self.inventory: int = 0
        self.pending_orders: deque[int] = deque()
        self.demand_history: deque[int] = deque(
            maxlen=self.cfg.state.demand_history_window
        )
        self.t: int = 0
        self.metrics = EpisodeMetrics()

        logger.info(
            "InventoryEnv initialised | capacity=%d actions=%s",
            self.cfg.max_inventory,
            self.action_quantities,
        )

    # ------------------------------------------------------------------
    # Gymnasium-compatible API
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[tuple, dict]:
        """
        Reset environment to start of a new episode.

        Returns
        -------
        obs : tuple
            Encoded initial state.
        info : dict
            Auxiliary information.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.demand_model.rng = self.rng

        self.inventory = self.cfg.initial_inventory
        lead_time = self.cfg.lead_time
        self.pending_orders = deque([0] * lead_time, maxlen=lead_time)
        self.demand_history = deque(
            maxlen=self.cfg.state.demand_history_window
        )
        self.t = 0
        self.metrics = EpisodeMetrics()

        obs = self._get_obs()
        return obs, {"time_step": self.t}

    def step(self, action_idx: int) -> tuple[tuple, float, bool, bool, dict]:
        """
        Advance environment by one time step.

        Parameters
        ----------
        action_idx : int
            Index into ``self.action_quantities``.

        Returns
        -------
        obs        : tuple   — encoded next state
        reward     : float   — immediate reward
        terminated : bool    — episode ended naturally
        truncated  : bool    — episode cut short (unused here)
        info       : dict    — diagnostic information
        """
        assert 0 <= action_idx < self.n_actions, (
            f"Invalid action index {action_idx}; must be in [0, {self.n_actions})"
        )

        order_qty = self.action_quantities[action_idx]

        # 1. Place order — arrives after lead_time steps
        self.pending_orders.append(order_qty)

        # 2. Receive oldest pending order
        arrived = self.pending_orders[0]  # deque rotates on next append
        self.inventory = min(
            self.inventory + arrived, self.cfg.max_inventory
        )

        # 3. Realise demand
        demand = self.demand_model.sample(self.t)
        self.demand_history.append(demand)

        # 4. Satisfy demand (lost-sales model — no backlogging)
        units_sold = min(self.inventory, demand)
        lost_sales = demand - units_sold
        self.inventory -= units_sold
        inventory_after = self.inventory  # held overnight

        # 5. Compute costs & reward
        revenue = units_sold * self.cost_cfg.unit_revenue
        holding_cost = inventory_after * self.cost_cfg.holding_cost
        shortage_cost = lost_sales * self.cost_cfg.shortage_cost
        ordering_cost = (
            (self.cost_cfg.ordering_cost_fixed if order_qty > 0 else 0.0)
            + order_qty * self.cost_cfg.ordering_cost_variable
        )
        reward = revenue - holding_cost - shortage_cost - ordering_cost

        # 6. Update metrics
        self.metrics.update(
            reward=reward,
            revenue=revenue,
            holding_cost=holding_cost,
            shortage_cost=shortage_cost,
            ordering_cost=ordering_cost,
            units_sold=units_sold,
            lost_sales=lost_sales,
            order_placed=(order_qty > 0),
            demand=demand,
        )

        # 7. Advance time
        self.t += 1
        terminated = self.t >= self.episode_length
        obs = self._get_obs()

        info = {
            "time_step": self.t,
            "demand": demand,
            "order_qty": order_qty,
            "arrived": arrived,
            "units_sold": units_sold,
            "lost_sales": lost_sales,
            "inventory": self.inventory,
            "reward_breakdown": {
                "revenue": revenue,
                "holding": -holding_cost,
                "shortage": -shortage_cost,
                "ordering": -ordering_cost,
            },
        }

        return obs, reward, terminated, False, info

    def action_space_size(self) -> int:
        return self.n_actions

    def state_space_size(self) -> int:
        return self.encoder.state_space_size()

    def render(self, mode: str = "human") -> str | None:
        line = (
            f"[t={self.t:3d}] "
            f"Inventory={self.inventory:3d}  "
            f"Pipeline={sum(self.pending_orders):3d}  "
            f"CumReward={self.metrics.total_reward:8.1f}  "
            f"ServiceLvl={self.metrics.avg_service_level:.2%}"
        )
        if mode == "human":
            print(line)
        return line

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> tuple:
        raw = RawState(
            inventory_level=self.inventory,
            pending_orders=list(self.pending_orders),
            demand_history=list(self.demand_history),
            time_step=self.t,
            episode_length=self.episode_length,
        )
        return self.encoder.encode(raw)
