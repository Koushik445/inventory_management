"""
MLOps/hparam_tuning.py
=======================
Grid-search hyperparameter tuning for DQN and Q-learning agents.

Every combination is run as a separate MLflow run nested inside a parent
"sweep" experiment.  Results are summarised in a CSV for easy comparison.

Usage
-----
    # From project root:
    python MLOps/hparam_tuning.py                         # full grid
    python MLOps/hparam_tuning.py --agent dqn --fast      # quick 3-ep smoke test
    python MLOps/hparam_tuning.py --config config/config.yaml

Design
------
  1. Define a parameter grid (dict of param → list of values)
  2. Expand into all combinations (Cartesian product)
  3. For each combination:
       a. Override config values
       b. Call train() inside a child MLflow run
       c. Record final eval_mean_reward
  4. Print ranked summary table and save to CSV
"""

from __future__ import annotations

import argparse
import csv
import itertools
import logging
import sys
from datetime import datetime
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train import train

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ---------------------------------------------------------------------------
# Parameter grids
# ---------------------------------------------------------------------------

DQN_GRID: dict[str, list] = {
    "agent.dqn.learning_rate":              [0.0001, 0.0005, 0.001],
    "agent.discount_factor":                [0.95, 0.99],
    "agent.dqn.batch_size":                 [32, 64],
    "agent.exploration.epsilon_decay":      [0.995, 0.997],
}

Q_LEARNING_GRID: dict[str, list] = {
    "agent.learning_rate":                  [0.05, 0.1, 0.2],
    "agent.discount_factor":                [0.95, 0.99],
    "agent.exploration.epsilon_decay":      [0.990, 0.995],
}


# ---------------------------------------------------------------------------
# Grid expansion helper
# ---------------------------------------------------------------------------

def expand_grid(grid: dict[str, list]) -> list[dict]:
    """Return all Cartesian combinations of the parameter grid."""
    keys   = list(grid.keys())
    values = list(grid.values())
    return [
        dict(zip(keys, combo))
        for combo in itertools.product(*values)
    ]


def _nested_set(d: dict, dotted_key: str, value) -> dict:
    """
    Set a value in a nested dict using a dot-separated key path.

    e.g. _nested_set({}, "agent.dqn.learning_rate", 0.001)
         → {"agent": {"dqn": {"learning_rate": 0.001}}}
    """
    keys = dotted_key.split(".")
    ref = d
    for k in keys[:-1]:
        ref = ref.setdefault(k, {})
    ref[keys[-1]] = value
    return d


def _build_overrides(flat_params: dict) -> dict:
    """Convert flat dot-notation params dict to nested override dict."""
    overrides: dict = {}
    for dotted_key, value in flat_params.items():
        _nested_set(overrides, dotted_key, value)
    return overrides


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------

def run_sweep(
    agent_type: str = "dqn",
    cfg_path: str | None = None,
    fast: bool = False,
    output_csv: str | None = None,
) -> list[dict]:
    """
    Execute a full hyperparameter sweep.

    Parameters
    ----------
    agent_type : "dqn" | "q_learning"
    cfg_path   : path to YAML config (None → default)
    fast       : if True, use only 3 episodes per run (smoke test)
    output_csv : path to save the results CSV

    Returns
    -------
    list[dict] — ranked results (best first by eval_mean_reward)
    """
    grid     = DQN_GRID if agent_type == "dqn" else Q_LEARNING_GRID
    combos   = expand_grid(grid)
    n_combos = len(combos)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path  = output_csv or f"MLOps/sweep_{agent_type}_{timestamp}.csv"

    logger.info("=" * 65)
    logger.info("Hyperparameter sweep | agent=%s | %d combinations", agent_type, n_combos)
    logger.info("=" * 65)

    results: list[dict] = []

    for idx, flat_params in enumerate(combos, 1):
        logger.info("\n[%d/%d] Params: %s", idx, n_combos, flat_params)

        overrides = _build_overrides(flat_params)
        overrides.setdefault("agent", {})["type"] = agent_type
        if fast:
            overrides.setdefault("training", {})["n_episodes"] = 3
            overrides.setdefault("training", {})["eval_frequency"] = 1

        try:
            summary = train(
                cfg_path=cfg_path,
                overrides=overrides,
                use_mlflow=True,
            )
            eval_reward     = summary.get("eval_mean_reward", float("-inf"))
            eval_service    = summary.get("eval_mean_service_level", 0.0)

        except Exception as exc:
            logger.error("Run %d failed: %s", idx, exc, exc_info=True)
            eval_reward  = float("-inf")
            eval_service = 0.0

        row = {
            "run_idx":              idx,
            "agent_type":           agent_type,
            "eval_mean_reward":     round(eval_reward, 2),
            "eval_mean_service":    round(eval_service, 4),
            **{k: v for k, v in flat_params.items()},
        }
        results.append(row)
        logger.info("  → eval_mean_reward=%.2f  service=%.4f", eval_reward, eval_service)

    # Sort best first
    results.sort(key=lambda r: r["eval_mean_reward"], reverse=True)

    # Print summary table
    logger.info("\n" + "=" * 65)
    logger.info("SWEEP RESULTS (ranked by eval_mean_reward)")
    logger.info("=" * 65)
    for rank, row in enumerate(results, 1):
        logger.info(
            "#%2d  reward=%8.2f  svc=%.4f  params=%s",
            rank,
            row["eval_mean_reward"],
            row["eval_mean_service"],
            {k: row[k] for k in flat_params},
        )

    # Save CSV
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    if results:
        fieldnames = list(results[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        logger.info("\nSweep results saved → %s", csv_path)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hyperparameter sweep for RL inventory agent")
    p.add_argument("--agent",   default="dqn",  choices=["dqn", "q_learning"])
    p.add_argument("--config",  default=None,   help="Path to YAML config")
    p.add_argument("--fast",    action="store_true", help="3-episode smoke test per combo")
    p.add_argument("--output",  default=None,   help="Output CSV path")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_sweep(
        agent_type=args.agent,
        cfg_path=args.config,
        fast=args.fast,
        output_csv=args.output,
    )
