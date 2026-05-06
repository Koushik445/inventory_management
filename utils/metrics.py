"""
utils/metrics.py
=================
Training metrics collection, moving-average smoothing, and CSV/JSON
persistence for later analysis (and MLflow integration in Phase 2).

Classes
-------
MetricsTracker  — append per-episode dicts, compute rolling stats, export
EarlyStopper    — patience-based stopping criterion
"""

from __future__ import annotations

import csv
import json
import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MetricsTracker
# ---------------------------------------------------------------------------

class MetricsTracker:
    """
    Accumulates episode-level metrics and exposes rolling statistics.

    Parameters
    ----------
    window : int
        Rolling window size for smoothed statistics (default 100).
    results_dir : path-like
        Directory where CSV and JSON artefacts are written.
    """

    def __init__(
        self,
        window: int = 100,
        results_dir: str | Path = "results",
    ) -> None:
        self.window = window
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self._records: list[dict] = []
        self._reward_window: deque[float] = deque(maxlen=window)
        self._service_window: deque[float] = deque(maxlen=window)
        self._best_reward: float = float("-inf")
        self._best_episode: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(self, episode_data: dict) -> None:
        """
        Append one episode's metrics dict.

        The dict must contain at least ``total_reward`` and ``episode``.
        """
        self._records.append(episode_data)
        self._reward_window.append(episode_data.get("total_reward", 0.0))
        self._service_window.append(episode_data.get("service_level", 0.0))

        reward = episode_data.get("total_reward", float("-inf"))
        if reward > self._best_reward:
            self._best_reward = reward
            self._best_episode = episode_data.get("episode", 0)

    def rolling_mean_reward(self) -> float:
        if not self._reward_window:
            return 0.0
        return float(np.mean(self._reward_window))

    def rolling_mean_service_level(self) -> float:
        if not self._service_window:
            return 0.0
        return float(np.mean(self._service_window))

    def summary(self) -> dict:
        """Return a summary of training progress so far."""
        if not self._records:
            return {}
        rewards = [r["total_reward"] for r in self._records]
        return {
            "episodes_completed": len(self._records),
            "best_reward": self._best_reward,
            "best_episode": self._best_episode,
            "rolling_mean_reward": self.rolling_mean_reward(),
            "rolling_mean_service_level": self.rolling_mean_service_level(),
            "all_time_mean_reward": float(np.mean(rewards)),
            "all_time_std_reward": float(np.std(rewards)),
        }

    def last(self) -> dict | None:
        return self._records[-1] if self._records else None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_csv(self, filename: str = "training_history.csv") -> Path:
        """Write all records to CSV.  Returns the file path."""
        if not self._records:
            logger.warning("MetricsTracker.to_csv called with no records.")
            return self.results_dir / filename

        path = self.results_dir / filename
        fieldnames = list(self._records[0].keys())

        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._records)

        logger.info("Training history saved → %s  (%d rows)", path, len(self._records))
        return path

    def to_json(self, filename: str = "training_history.json") -> Path:
        """Write all records to a JSON array.  Returns the file path."""
        path = self.results_dir / filename
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self._records, fh, indent=2)
        logger.info("Training history saved → %s", path)
        return path

    def save_summary(self, filename: str = "summary.json") -> Path:
        path = self.results_dir / filename
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.summary(), fh, indent=2)
        return path

    def __len__(self) -> int:
        return len(self._records)


# ---------------------------------------------------------------------------
# EarlyStopper
# ---------------------------------------------------------------------------

class EarlyStopper:
    """
    Stops training when the rolling reward improvement stalls.

    Parameters
    ----------
    patience  : int   — number of evaluation calls without improvement
    min_delta : float — minimum improvement to count as meaningful progress
    """

    def __init__(self, patience: int = 100, min_delta: float = 0.01) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._best: float = float("-inf")
        self._counter: int = 0
        self._triggered: bool = False

    def step(self, metric: float) -> bool:
        """
        Update stopper with the latest metric value.

        Returns
        -------
        bool — True if training should stop.
        """
        if self._triggered:
            return True

        if metric > self._best + self.min_delta:
            self._best = metric
            self._counter = 0
        else:
            self._counter += 1

        if self._counter >= self.patience:
            self._triggered = True
            logger.info(
                "EarlyStopper triggered after %d evaluations without improvement "
                "(best=%.4f).",
                self.patience,
                self._best,
            )

        return self._triggered

    @property
    def should_stop(self) -> bool:
        return self._triggered

    def reset(self) -> None:
        self._best = float("-inf")
        self._counter = 0
        self._triggered = False
