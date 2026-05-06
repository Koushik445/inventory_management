"""
agent/baseline_policies.py
===========================
Baseline (heuristic) policies for comparison against DQN / Q-learning.

Three baselines are provided:

1. **RandomPolicy**     — uniformly random order quantity (lower bound)
2. **EOQPolicy**        — Economic Order Quantity reorder-point policy
3. **FixedOrderPolicy** — always order a constant quantity

All share a minimal interface compatible with the training/evaluation loops:
    select_action(state, training=False) → int

References
----------
  Harris (1913). How Many Parts to Make at Once. Factory, The Magazine of Management.
  Arrow, Harris & Marschak (1951). Optimal Inventory Policy. Econometrica.
"""

from __future__ import annotations

import logging
import math

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base (duck-typed — no ABC overhead)
# ---------------------------------------------------------------------------

class BaselinePolicy:
    """Minimal interface shared by all baseline policies."""

    name: str = "BaselinePolicy"

    def select_action(self, state, training: bool = False) -> int:
        raise NotImplementedError

    def reset(self) -> None:
        """Optional per-episode reset."""

    def evaluate(self, env, n_episodes: int = 10) -> dict:
        """Run greedy evaluation episodes and return summary metrics."""
        rewards, service_levels = [], []

        for _ in range(n_episodes):
            self.reset()
            state, _ = env.reset()
            total_reward = 0.0
            terminated = False

            while not terminated:
                action = self.select_action(state)
                next_state, reward, terminated, _, _ = env.step(action)
                total_reward += reward
                state = next_state

            rewards.append(total_reward)
            service_levels.append(env.metrics.avg_service_level)

        return {
            "policy":                  self.name,
            "eval_mean_reward":        float(np.mean(rewards)),
            "eval_std_reward":         float(np.std(rewards)),
            "eval_min_reward":         float(np.min(rewards)),
            "eval_max_reward":         float(np.max(rewards)),
            "eval_mean_service_level": float(np.mean(service_levels)),
        }


# ---------------------------------------------------------------------------
# 1. Random policy
# ---------------------------------------------------------------------------

class RandomPolicy(BaselinePolicy):
    """Selects a uniformly random action — provides a hard lower bound."""

    name = "random"

    def __init__(self, n_actions: int, seed: int = 0) -> None:
        self.n_actions = n_actions
        self._rng = np.random.default_rng(seed)

    def select_action(self, state, training: bool = False) -> int:
        return int(self._rng.integers(self.n_actions))


# ---------------------------------------------------------------------------
# 2. EOQ / reorder-point policy
# ---------------------------------------------------------------------------

class EOQPolicy(BaselinePolicy):
    """
    Classic Economic Order Quantity policy with reorder point (s, Q).

    Orders Q* units whenever on-hand inventory falls at or below reorder
    point *s*, where Q* minimises total annual ordering + holding cost.

    Q* = sqrt(2 · D · K / h)
    s  = lead_time · d_avg + safety_stock

    Parameters
    ----------
    order_quantities : list[int]  — discrete action set from config
    demand_mean      : float      — estimated mean daily demand
    holding_cost     : float      — per-unit holding cost
    ordering_cost    : float      — fixed ordering cost
    lead_time        : int        — procurement lead time (days)
    safety_factor    : float      — multiplier on lead-time demand for safety stock
    """

    name = "eoq"

    def __init__(
        self,
        order_quantities: list[int],
        demand_mean: float,
        holding_cost: float,
        ordering_cost: float,
        lead_time: int,
        safety_factor: float = 1.5,
    ) -> None:
        self.order_quantities = order_quantities
        self.demand_mean = demand_mean

        # EOQ formula
        eoq = math.sqrt(2 * demand_mean * ordering_cost / max(holding_cost, 1e-6))
        # Snap to nearest available order quantity
        self._order_qty = min(
            order_quantities,
            key=lambda q: abs(q - eoq) if q > 0 else float("inf"),
        )
        # Find its action index
        self._order_action = order_quantities.index(self._order_qty)

        self.reorder_point = int(lead_time * demand_mean * safety_factor)
        self._no_order_action = 0   # assumes order_quantities[0] == 0

        logger.info(
            "EOQPolicy | EOQ=%.1f → qty=%d (action=%d) reorder_point=%d",
            eoq, self._order_qty, self._order_action, self.reorder_point,
        )

    def select_action(self, state, training: bool = False) -> int:
        """
        Order if on-hand inventory ≤ reorder point, else hold.

        State index 0 is assumed to be the (discretised) inventory level.
        """
        # state is a tuple; index 0 ≈ inventory bin
        # We map bin index back to approximate inventory level
        inventory_estimate = state[0] if hasattr(state, "__getitem__") else 0
        if inventory_estimate <= self.reorder_point:
            return self._order_action
        return self._no_order_action


# ---------------------------------------------------------------------------
# 3. Fixed-order policy
# ---------------------------------------------------------------------------

class FixedOrderPolicy(BaselinePolicy):
    """
    Always orders a fixed quantity every period.

    Parameters
    ----------
    order_quantities : list[int]
    fixed_qty        : int  — quantity to order every step
                              (snapped to nearest available action)
    """

    name = "fixed_order"

    def __init__(self, order_quantities: list[int], fixed_qty: int = 20) -> None:
        # Snap to nearest action
        best = min(order_quantities, key=lambda q: abs(q - fixed_qty))
        self._action = order_quantities.index(best)
        self._qty = best
        logger.info(
            "FixedOrderPolicy | qty=%d (action=%d)", self._qty, self._action
        )

    def select_action(self, state, training: bool = False) -> int:
        return self._action


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_baseline_policies(cfg, n_actions: int) -> list[BaselinePolicy]:
    """
    Instantiate all configured baseline policies.

    Parameters
    ----------
    cfg      : ConfigNamespace — master config
    n_actions: int

    Returns
    -------
    list[BaselinePolicy]
    """
    env_cfg  = cfg.environment
    cost_cfg = env_cfg.costs
    qtys     = list(env_cfg.actions.order_quantities)

    policies: list[BaselinePolicy] = [
        RandomPolicy(n_actions=n_actions, seed=cfg.project.seed),
        FixedOrderPolicy(order_quantities=qtys, fixed_qty=20),
        EOQPolicy(
            order_quantities=qtys,
            demand_mean=env_cfg.demand.mean,
            holding_cost=cost_cfg.holding_cost,
            ordering_cost=cost_cfg.ordering_cost_fixed,
            lead_time=env_cfg.lead_time,
        ),
    ]
    return policies
