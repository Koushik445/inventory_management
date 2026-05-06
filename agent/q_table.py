"""
agent/q_table.py
=================
Sparse Q-table implementation backed by a Python defaultdict.

Design choices
--------------
* **Sparse storage** — only states that are actually visited consume memory,
  making the table practical even for large discrete state spaces.
* **Lazy initialisation** — Q-values for unseen (state, action) pairs are
  initialised on first access according to the configured strategy.
* **Serialisable** — the table can be saved/loaded as a JSON or numpy file,
  enabling checkpointing and MLflow artifact logging.

Initialisation strategies
--------------------------
* ``zero``       — Q(s,a) = 0 for all s, a  (pessimistic baseline)
* ``random``     — Q(s,a) ~ Uniform(-1, 1)  (breaks symmetry)
* ``optimistic`` — Q(s,a) = V > 0           (encourages early exploration)
"""

from __future__ import annotations

import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np

logger = logging.getLogger(__name__)


class QTable:
    """
    Sparse tabular Q-function: Q : S × A → ℝ.

    Parameters
    ----------
    n_actions : int
        Size of the discrete action space.
    init_strategy : str
        One of ``"zero"``, ``"random"``, ``"optimistic"``.
    optimistic_value : float
        Initial Q-value used when ``init_strategy == "optimistic"``.
    rng : numpy Generator, optional
        RNG for random initialisation.
    """

    def __init__(
        self,
        n_actions: int,
        init_strategy: str = "optimistic",
        optimistic_value: float = 10.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.n_actions = n_actions
        self.init_strategy = init_strategy.lower()
        self.optimistic_value = optimistic_value
        self.rng = rng if rng is not None else np.random.default_rng()

        self._table: dict[tuple, np.ndarray] = {}
        self._visit_counts: dict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(n_actions, dtype=np.int64)
        )

    # ------------------------------------------------------------------
    # Core access
    # ------------------------------------------------------------------

    def __getitem__(self, state: tuple) -> np.ndarray:
        """Return the Q-value vector for *state*, initialising if absent."""
        if state not in self._table:
            self._table[state] = self._initialise()
        return self._table[state]

    def __setitem__(self, state: tuple, values: np.ndarray) -> None:
        self._table[state] = values

    def __contains__(self, state: tuple) -> bool:
        return state in self._table

    def __len__(self) -> int:
        return len(self._table)

    def __iter__(self) -> Iterator[tuple]:
        return iter(self._table)

    # ------------------------------------------------------------------
    # Q-update
    # ------------------------------------------------------------------

    def update(
        self,
        state: tuple,
        action: int,
        target: float,
        alpha: float,
    ) -> float:
        """
        Apply a single Q-learning update.

            Q(s,a) ← Q(s,a) + α · (target − Q(s,a))

        Parameters
        ----------
        state  : tuple  — current encoded state
        action : int    — action taken
        target : float  — TD target (r + γ · max_a' Q(s', a'))
        alpha  : float  — learning rate

        Returns
        -------
        float — TD error (before update)
        """
        q_vals = self[state]
        td_error = target - q_vals[action]
        q_vals[action] += alpha * td_error
        self._visit_counts[state][action] += 1
        return td_error

    # ------------------------------------------------------------------
    # Greedy policy
    # ------------------------------------------------------------------

    def greedy_action(self, state: tuple, rng: np.random.Generator) -> int:
        """Return the greedy action, breaking ties uniformly at random."""
        q_vals = self[state]
        return int(rng.choice(np.flatnonzero(q_vals == q_vals.max())))

    def max_q(self, state: tuple) -> float:
        """Return max_a Q(s,a)."""
        return float(self[state].max())

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def visit_count(self, state: tuple, action: int) -> int:
        return int(self._visit_counts[state][action])

    def total_visits(self) -> int:
        return int(sum(v.sum() for v in self._visit_counts.values()))

    def n_states_visited(self) -> int:
        return len(self._table)

    def q_value_stats(self) -> dict:
        """Summary statistics over all stored Q-values."""
        if not self._table:
            return {}
        all_q = np.concatenate(list(self._table.values()))
        return {
            "q_mean": float(all_q.mean()),
            "q_std": float(all_q.std()),
            "q_min": float(all_q.min()),
            "q_max": float(all_q.max()),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialise Q-table to disk (pickle format)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_actions": self.n_actions,
            "init_strategy": self.init_strategy,
            "optimistic_value": self.optimistic_value,
            "table": self._table,
            "visit_counts": dict(self._visit_counts),
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Q-table saved to %s  (states=%d)", path, len(self))

    @classmethod
    def load(cls, path: str | Path, rng: np.random.Generator | None = None) -> "QTable":
        """Deserialise a previously saved Q-table."""
        path = Path(path)
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        instance = cls(
            n_actions=payload["n_actions"],
            init_strategy=payload["init_strategy"],
            optimistic_value=payload["optimistic_value"],
            rng=rng,
        )
        instance._table = payload["table"]
        instance._visit_counts = defaultdict(
            lambda: np.zeros(payload["n_actions"], dtype=np.int64),
            payload["visit_counts"],
        )
        logger.info("Q-table loaded from %s  (states=%d)", path, len(instance))
        return instance

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _initialise(self) -> np.ndarray:
        if self.init_strategy == "zero":
            return np.zeros(self.n_actions, dtype=np.float64)
        elif self.init_strategy == "random":
            return self.rng.uniform(-1.0, 1.0, size=self.n_actions)
        elif self.init_strategy == "optimistic":
            return np.full(self.n_actions, self.optimistic_value, dtype=np.float64)
        else:
            raise ValueError(f"Unknown Q-table init strategy: '{self.init_strategy}'")

    def __repr__(self) -> str:
        return (
            f"QTable(n_actions={self.n_actions}, "
            f"states_visited={len(self)}, "
            f"total_updates={self.total_visits()})"
        )
