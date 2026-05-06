"""
agent/q_learning_agent.py
==========================
Tabular Q-learning agent for the inventory optimisation environment.

Algorithm
---------
Q-learning (Watkins, 1989) is an off-policy TD(0) control algorithm.
The update rule at each time step is:

    Q(s_t, a_t) ← Q(s_t, a_t)
                  + α · [r_{t+1} + γ · max_{a'} Q(s_{t+1}, a') − Q(s_t, a_t)]

where
    α ∈ (0, 1]   — learning rate
    γ ∈ [0, 1]   — discount factor
    max_{a'}     — greedy bootstrap (makes Q-learning off-policy)

The agent wraps a QTable for value storage and an ExplorationStrategy for
action selection.  All hyper-parameters are loaded from the config file so
experiments can be reproduced and compared without touching source code.

References
----------
    Watkins (1989). Learning from Delayed Rewards. PhD thesis, Cambridge.
    Sutton & Barto (2018). Reinforcement Learning, 2nd ed., Chapter 6.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .exploration import ExplorationStrategy, build_exploration_strategy
from .q_table import QTable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-episode training record
# ---------------------------------------------------------------------------

@dataclass
class EpisodeRecord:
    """Lightweight record of one training episode's outcomes."""
    episode: int
    total_reward: float
    avg_td_error: float
    n_steps: int
    exploration_info: dict
    q_stats: dict
    service_level: float = 0.0

    def to_dict(self) -> dict:
        return {
            "episode": self.episode,
            "total_reward": round(self.total_reward, 4),
            "avg_td_error": round(self.avg_td_error, 6),
            "n_steps": self.n_steps,
            "service_level": round(self.service_level, 4),
            **{f"explore_{k}": v for k, v in self.exploration_info.items()},
            **{f"q_{k}": v for k, v in self.q_stats.items()},
        }


# ---------------------------------------------------------------------------
# Q-Learning Agent
# ---------------------------------------------------------------------------

class QLearningAgent:
    """
    Tabular Q-learning agent.

    Parameters
    ----------
    n_actions : int
        Number of discrete actions in the environment.
    agent_cfg : ConfigNamespace
        The ``agent`` section of the master config.
    seed : int, optional
        RNG seed for reproducibility.
    """

    def __init__(
        self,
        n_actions: int,
        agent_cfg,
        seed: int = 42,
    ) -> None:
        self.n_actions = n_actions
        self.alpha: float = agent_cfg.learning_rate
        self.gamma: float = agent_cfg.discount_factor

        self.rng = np.random.default_rng(seed)

        # Q-table
        self.q_table = QTable(
            n_actions=n_actions,
            init_strategy=agent_cfg.q_init,
            optimistic_value=agent_cfg.get("optimistic_value", 10.0),
            rng=self.rng,
        )

        # Exploration strategy
        self.exploration: ExplorationStrategy = build_exploration_strategy(
            agent_cfg.exploration, n_actions=n_actions
        )

        # Training counters
        self.total_steps: int = 0
        self.total_episodes: int = 0
        self._episode_td_errors: list[float] = []

        logger.info(
            "QLearningAgent | α=%.3f γ=%.3f actions=%d init=%s exploration=%s",
            self.alpha,
            self.gamma,
            n_actions,
            agent_cfg.q_init,
            agent_cfg.exploration.strategy,
        )

    # ------------------------------------------------------------------
    # Core RL interface
    # ------------------------------------------------------------------

    def select_action(self, state: tuple, training: bool = True) -> int:
        """
        Choose an action for the given state.

        Parameters
        ----------
        state    : tuple  — encoded environment state
        training : bool   — if False, act greedily (evaluation mode)

        Returns
        -------
        int — action index
        """
        q_values = self.q_table[state]

        if not training:
            return self.q_table.greedy_action(state, self.rng)

        return self.exploration.select_action(
            q_values, rng=self.rng, state=state
        )

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
        terminated: bool,
    ) -> float:
        """
        Apply the Q-learning update for a single transition (s, a, r, s').

        Parameters
        ----------
        state      : tuple — encoded state at time t
        action     : int   — action taken
        reward     : float — immediate reward r_{t+1}
        next_state : tuple — encoded state at time t+1
        terminated : bool  — True if s' is terminal

        Returns
        -------
        float — TD error magnitude |δ|
        """
        # Bootstrap value
        if terminated:
            bootstrap = 0.0
        else:
            bootstrap = self.q_table.max_q(next_state)

        td_target = reward + self.gamma * bootstrap
        td_error = self.q_table.update(state, action, td_target, self.alpha)
        self._episode_td_errors.append(abs(td_error))

        self.total_steps += 1
        return abs(td_error)

    def end_episode(self) -> EpisodeRecord:
        """
        Finalise one episode: decay exploration and return a summary record.

        Returns
        -------
        EpisodeRecord
        """
        self.total_episodes += 1

        avg_td = float(np.mean(self._episode_td_errors)) if self._episode_td_errors else 0.0
        record = EpisodeRecord(
            episode=self.total_episodes,
            total_reward=0.0,   # caller fills this in from env metrics
            avg_td_error=avg_td,
            n_steps=len(self._episode_td_errors),
            exploration_info=self.exploration.info,
            q_stats=self.q_table.q_value_stats(),
        )

        # Decay exploration schedule
        self.exploration.step()

        # Reset per-episode accumulators
        self._episode_td_errors = []

        return record

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, env, n_episodes: int = 10) -> dict:
        """
        Run greedy evaluation episodes (no exploration, no Q updates).

        Parameters
        ----------
        env        : InventoryEnv — fully-reset environment
        n_episodes : int          — number of evaluation rollouts

        Returns
        -------
        dict of aggregated metrics
        """
        rewards, service_levels = [], []

        for _ in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0.0
            terminated = False

            while not terminated:
                action = self.select_action(state, training=False)
                next_state, reward, terminated, _, _ = env.step(action)
                total_reward += reward
                state = next_state

            rewards.append(total_reward)
            service_levels.append(env.metrics.avg_service_level)

        return {
            "eval_mean_reward": float(np.mean(rewards)),
            "eval_std_reward": float(np.std(rewards)),
            "eval_min_reward": float(np.min(rewards)),
            "eval_max_reward": float(np.max(rewards)),
            "eval_mean_service_level": float(np.mean(service_levels)),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """Save agent state (Q-table + metadata) to *directory*."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.q_table.save(directory / "q_table.pkl")
        logger.info(
            "Agent checkpoint saved | episodes=%d steps=%d states=%d",
            self.total_episodes,
            self.total_steps,
            len(self.q_table),
        )

    def load(self, directory: str | Path) -> None:
        """Load a previously saved Q-table from *directory*."""
        directory = Path(directory)
        self.q_table = QTable.load(directory / "q_table.pkl", rng=self.rng)
        logger.info("Agent loaded from %s", directory)

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"QLearningAgent("
            f"α={self.alpha}, γ={self.gamma}, "
            f"episodes={self.total_episodes}, "
            f"steps={self.total_steps}, "
            f"states_visited={len(self.q_table)})"
        )
