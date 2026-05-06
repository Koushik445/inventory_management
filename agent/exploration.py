"""
agent/exploration.py
=====================
Exploration strategies for the Q-learning agent.

Three canonical strategies are implemented:

1. **ε-greedy**     — simplest; explore randomly with probability ε, else greedy.
2. **Softmax**      — Boltzmann action selection, temperature-annealed.
3. **UCB**          — Upper Confidence Bound; favours under-explored actions.

All strategies share a common interface:
    select_action(q_values, **kwargs) -> int

References
----------
    Sutton & Barto (2018), Chapters 2 & 6.
    Auer, Cesa-Bianchi & Fischer (2002) — UCB1.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class ExplorationStrategy(ABC):
    """Abstract interface for all exploration strategies."""

    @abstractmethod
    def select_action(
        self,
        q_values: np.ndarray,
        rng: np.random.Generator,
        **kwargs,
    ) -> int:
        """Return an action index given the current Q-value estimates."""

    def step(self) -> None:
        """Called once per time step — subclasses update decay schedules here."""

    def reset(self) -> None:
        """Reset internal counters (e.g., at the start of evaluation)."""

    @property
    def info(self) -> dict:
        """Return diagnostic info (e.g., current ε) for logging."""
        return {}


# ---------------------------------------------------------------------------
# ε-greedy
# ---------------------------------------------------------------------------

class EpsilonGreedy(ExplorationStrategy):
    """
    ε-greedy exploration with multiplicative epsilon decay.

    With probability ε a uniformly random action is chosen; otherwise the
    action with highest Q-value is selected (ties broken randomly).

    Parameters
    ----------
    epsilon_start : float
        Initial exploration probability (typically 1.0).
    epsilon_end : float
        Minimum exploration probability (floor).
    epsilon_decay : float
        Multiplicative factor applied per call to ``step()``.
    """

    def __init__(
        self,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
    ) -> None:
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

    def select_action(
        self,
        q_values: np.ndarray,
        rng: np.random.Generator,
        **kwargs,
    ) -> int:
        if rng.random() < self.epsilon:
            return int(rng.integers(len(q_values)))          # explore
        return int(rng.choice(np.flatnonzero(q_values == q_values.max())))  # exploit

    def step(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def reset(self) -> None:
        pass  # do not reset epsilon during evaluation

    @property
    def info(self) -> dict:
        return {"epsilon": round(self.epsilon, 4)}


# ---------------------------------------------------------------------------
# Softmax (Boltzmann)
# ---------------------------------------------------------------------------

class SoftmaxExploration(ExplorationStrategy):
    """
    Boltzmann action selection.

    Actions are sampled proportionally to exp(Q / τ).  As τ → 0 the policy
    becomes greedy; as τ → ∞ it becomes uniform random.

    Parameters
    ----------
    temperature : float
        Initial Boltzmann temperature τ.
    min_temperature : float
        Lower bound on τ during annealing.
    decay : float
        Multiplicative decay applied per ``step()`` call.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        min_temperature: float = 0.01,
        decay: float = 0.995,
    ) -> None:
        self.temperature = temperature
        self.min_temperature = min_temperature
        self.decay = decay

    def select_action(
        self,
        q_values: np.ndarray,
        rng: np.random.Generator,
        **kwargs,
    ) -> int:
        # Numerically stable softmax
        q_shifted = q_values - q_values.max()
        exp_q = np.exp(q_shifted / max(self.temperature, 1e-8))
        probs = exp_q / exp_q.sum()
        return int(rng.choice(len(q_values), p=probs))

    def step(self) -> None:
        self.temperature = max(
            self.min_temperature, self.temperature * self.decay
        )

    @property
    def info(self) -> dict:
        return {"temperature": round(self.temperature, 4)}


# ---------------------------------------------------------------------------
# UCB — Upper Confidence Bound
# ---------------------------------------------------------------------------

class UCBExploration(ExplorationStrategy):
    """
    UCB1-style exploration for finite action sets.

    Action scores = Q(s,a) + c · √(ln N / n_a)
    where N is total visits to state and n_a is visits to action a.

    Parameters
    ----------
    c : float
        Exploration constant — higher values favour exploration.
    n_actions : int
        Number of available actions (required for visit count initialisation).
    """

    def __init__(self, c: float = 1.0, n_actions: int = 6) -> None:
        self.c = c
        self.n_actions = n_actions
        self._visit_counts: dict[tuple, np.ndarray] = {}
        self._total_visits: dict[tuple, int] = {}

    def select_action(
        self,
        q_values: np.ndarray,
        rng: np.random.Generator,
        state: tuple | None = None,
        **kwargs,
    ) -> int:
        if state is None:
            # Fallback to greedy if state not supplied
            return int(q_values.argmax())

        if state not in self._visit_counts:
            self._visit_counts[state] = np.zeros(len(q_values))
            self._total_visits[state] = 0

        n_total = self._total_visits[state]
        n_actions_arr = self._visit_counts[state]

        # Actions never taken get +∞ bonus → always explored first
        with np.errstate(divide="ignore", invalid="ignore"):
            bonus = np.where(
                n_actions_arr == 0,
                np.inf,
                self.c * np.sqrt(math.log(n_total + 1) / n_actions_arr),
            )

        ucb_scores = q_values + bonus
        action = int(rng.choice(np.flatnonzero(ucb_scores == ucb_scores.max())))

        # Update counts
        self._visit_counts[state][action] += 1
        self._total_visits[state] += 1

        return action

    def reset(self) -> None:
        self._visit_counts.clear()
        self._total_visits.clear()

    @property
    def info(self) -> dict:
        return {"ucb_c": self.c, "n_states_visited": len(self._visit_counts)}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_exploration_strategy(
    exploration_cfg, n_actions: int
) -> ExplorationStrategy:
    """
    Instantiate the configured exploration strategy.

    Parameters
    ----------
    exploration_cfg : ConfigNamespace
        The ``agent.exploration`` config section.
    n_actions : int
        Size of the action space.
    """
    strategy = exploration_cfg.strategy.lower()

    if strategy == "epsilon_greedy":
        return EpsilonGreedy(
            epsilon_start=exploration_cfg.epsilon_start,
            epsilon_end=exploration_cfg.epsilon_end,
            epsilon_decay=exploration_cfg.epsilon_decay,
        )
    elif strategy == "softmax":
        return SoftmaxExploration(
            temperature=exploration_cfg.softmax_temperature,
        )
    elif strategy == "ucb":
        return UCBExploration(
            c=exploration_cfg.ucb_c,
            n_actions=n_actions,
        )
    else:
        raise ValueError(
            f"Unknown exploration strategy '{strategy}'. "
            "Choose from: epsilon_greedy, softmax, ucb."
        )
