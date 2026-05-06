"""
agent/epsilon_scheduler.py
===========================
Epsilon scheduler for DQN epsilon-greedy exploration.

Supports three decay modes:
  - exponential : ε ← max(ε_min, ε * decay)          [default, per episode]
  - linear      : ε ← max(ε_min, ε_start - step * Δ) [uniform linear decay]
  - step        : ε drops at fixed milestones

All modes honour an epsilon_min floor.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class EpsilonScheduler:
    """
    Tracks and decays epsilon for DQN exploration.

    Parameters
    ----------
    exploration_cfg : ConfigNamespace — ``agent.exploration`` config block
    """

    def __init__(self, exploration_cfg) -> None:
        self.epsilon_start: float = exploration_cfg.epsilon_start
        self.epsilon_min:   float = exploration_cfg.epsilon_end
        self.decay_mode:    str   = exploration_cfg.get("decay_mode", "exponential")

        self.epsilon: float = self.epsilon_start

        # Exponential mode
        self._exp_decay: float = exploration_cfg.epsilon_decay

        # Linear mode
        self._linear_steps: int   = exploration_cfg.get("linear_decay_steps", 1000)
        self._linear_delta: float = (
            (self.epsilon_start - self.epsilon_min) / max(self._linear_steps, 1)
        )
        self._step_count: int = 0

        logger.info(
            "EpsilonScheduler | mode=%s ε_start=%.3f ε_min=%.3f",
            self.decay_mode, self.epsilon_start, self.epsilon_min,
        )

    def step(self) -> None:
        """Advance the scheduler by one episode."""
        self._step_count += 1

        if self.decay_mode == "exponential":
            self.epsilon = max(self.epsilon_min, self.epsilon * self._exp_decay)

        elif self.decay_mode == "linear":
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon_start - self._step_count * self._linear_delta,
            )

        elif self.decay_mode == "step":
            # Halve every 200 episodes
            milestones = [200, 400, 600, 800]
            if self._step_count in milestones:
                self.epsilon = max(self.epsilon_min, self.epsilon * 0.5)

    def reset(self) -> None:
        """Reset to initial epsilon (useful for hyperparameter sweeps)."""
        self.epsilon = self.epsilon_start
        self._step_count = 0

    @property
    def info(self) -> dict:
        return {
            "epsilon": round(self.epsilon, 4),
            "steps": self._step_count,
            "mode": self.decay_mode,
        }

    def __repr__(self) -> str:
        return (
            f"EpsilonScheduler(mode={self.decay_mode}, "
            f"ε={self.epsilon:.4f}, steps={self._step_count})"
        )
