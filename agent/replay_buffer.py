"""
agent/replay_buffer.py
=======================
Experience replay buffer for DQN training.

Stores (s, a, r, s', done) transitions and returns random mini-batches
as named-tuple batches for efficient PyTorch training.

References
----------
  Mnih et al. (2015). Human-level control through deep reinforcement learning.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Single transition
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    """One (s, a, r, s', done) experience tuple."""
    state:      np.ndarray
    action:     int
    reward:     float
    next_state: np.ndarray
    done:       bool


# ---------------------------------------------------------------------------
# Batch (returned by sample())
# ---------------------------------------------------------------------------

class TransitionBatch(NamedTuple):
    """Batched arrays ready for PyTorch tensor conversion."""
    states:      np.ndarray   # (B, state_dim)  float32
    actions:     np.ndarray   # (B,)             int64
    rewards:     np.ndarray   # (B,)             float32
    next_states: np.ndarray   # (B, state_dim)  float32
    dones:       np.ndarray   # (B,)             float32  (0/1)


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """
    Fixed-capacity circular replay buffer using a deque.

    Parameters
    ----------
    capacity : int  — maximum number of transitions to store
    seed     : int  — RNG seed for reproducible sampling
    """

    def __init__(self, capacity: int = 50_000, seed: int = 42) -> None:
        self.capacity = capacity
        self._buffer: deque[Transition] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push(self, transition: Transition) -> None:
        """Add a transition to the buffer (evicts oldest if full)."""
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> TransitionBatch:
        """
        Draw a random mini-batch without replacement.

        Parameters
        ----------
        batch_size : int — number of transitions to sample

        Returns
        -------
        TransitionBatch — stacked numpy arrays
        """
        if batch_size > len(self._buffer):
            raise ValueError(
                f"Requested batch_size={batch_size} > buffer size={len(self._buffer)}"
            )
        batch: list[Transition] = self._rng.sample(self._buffer, batch_size)

        return TransitionBatch(
            states      = np.stack([t.state      for t in batch]).astype(np.float32),
            actions     = np.array([t.action     for t in batch], dtype=np.int64),
            rewards     = np.array([t.reward     for t in batch], dtype=np.float32),
            next_states = np.stack([t.next_state for t in batch]).astype(np.float32),
            dones       = np.array([float(t.done) for t in batch], dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"ReplayBuffer(size={len(self)}/{self.capacity})"
