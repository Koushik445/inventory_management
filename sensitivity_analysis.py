"""
sensitivity_analysis.py
========================
Parameter sensitivity analysis for the RL inventory agent.

Strategy
--------
For each target parameter, sweep a range of values, run a short training
session (or eval-only if a base model exists), and record how key metrics
change.  Results are saved to ``results/sensitivity_results.json`` and
plotted as tornado charts.

Usage
-----
    python sensitivity_analysis.py --episodes 200 --sweeps 5
    python sensitivity_analysis.py --params holding_cost shortage_cost
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from config import load_config
from environment import InventoryEnv
from agent import QLearningAgent, DQNAgent, build_baseline_policies
from utils import setup_logging, set_global_seed

logger = logging.getLogger(__name__)

# ── Parameters to sweep ────────────────────────────────────────────────────
SWEEP_PARAMS = {
    "holding_cost": {
        "path": ["environment", "costs", "holding_cost"],
        "values": [0.25, 0.5, 1.0, 2.0, 4.0],
        "label": "Holding Cost ($/unit/day)",
    },
    "shortage_cost": {
        "path": ["environment", "costs", "shortage_cost"],
        "values": [2.5, 5.0, 10.0, 20.0, 40.0],
        "label": "Shortage Cost ($/unit)",
    },
    "ordering_cost_fixed": {
        "path": ["environment", "costs", "ordering_cost_fixed"],
        "values": [10, 25, 50, 100, 200],
        "label": "Fixed Ordering Cost ($)",
    },
    "demand_mean": {
        "path": ["environment", "demand", "mean"],
        "values": [10.0, 15.0, 20.0, 25.0, 30.0],
        "label": "Mean Daily Demand (units)",
    },
    "lead_time": {
        "path": ["environment", "lead_time"],
        "values": [0, 1, 2, 4, 7],
        "label": "Lead Time (days)",
    },
    "epsilon_decay": {
        "path": ["agent", "exploration", "epsilon_decay"],
        "values": [0.990, 0.995, 0.997, 0.999, 0.9995],
        "label": "ε-Decay Rate",
    },
    "discount_factor": {
        "path": ["agent", "discount_factor"],
        "values": [0.90, 0.95, 0.99, 0.995, 0.999],
        "label": "Discount Factor (γ)",
    },
    "seasonality_amplitude": {
        "path": ["environment", "demand", "seasonality", "amplitude"],
        "values": [0.0, 0.1, 0.3, 0.5, 0.7],
        "label": "Seasonality Amplitude",
    },
}


def _set_nested(d: dict, path: list[str], value: Any) -> None:
    """Set a deeply nested dict key via a key-path list."""
    for key in path[:-1]:
        d = d[key]
    d[path[-1]] = value


def _get_nested(d: dict, path: list[str]) -> Any:
    for key in path:
        d = d[key]
    return d


def run_quick_eval(cfg, n_episodes: int = 30) -> dict[str, float]:
    """Train a fresh Q-learning agent for n_episodes and return metrics."""
    env = InventoryEnv(cfg, seed=cfg.project.seed)
    agent = QLearningAgent(
        n_actions=env.action_space_size(),
        agent_cfg=cfg.agent,
        seed=cfg.project.seed,
    )

    rewards: list[float] = []
    service_levels: list[float] = []

    for _ in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0.0
        terminated = False
        while not terminated:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, _, _ = env.step(action)
            agent.update(state, action, reward, next_state, terminated)
            state = next_state
            total_reward += reward
        agent.end_episode()
        rewards.append(total_reward)
        service_levels.append(env.metrics.avg_service_level)

    # Final greedy eval
    eval_env = InventoryEnv(cfg, seed=cfg.project.seed + 1)
    eval_r: list[float] = []
    eval_svc: list[float] = []
    for _ in range(10):
        state, _ = eval_env.reset()
        total_reward = 0.0
        terminated = False
        while not terminated:
            action = agent.select_action(state, training=False)
            state, reward, terminated, _, _ = eval_env.step(action)
            total_reward += reward
        eval_r.append(total_reward)
        eval_svc.append(eval_env.metrics.avg_service_level)

    return {
        "mean_reward": float(np.mean(eval_r)),
        "std_reward": float(np.std(eval_r)),
        "mean_service_level": float(np.mean(eval_svc)),
        "train_mean_reward": float(np.mean(rewards[-10:])),
    }


def run_sensitivity_analysis(
    cfg_path: str | None = None,
    param_names: list[str] | None = None,
    n_episodes: int = 150,
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    """
    Run sensitivity sweep across all (or selected) parameters.

    Returns
    -------
    dict — full sensitivity report
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(cfg_path)
    setup_logging(level="WARNING")
    set_global_seed(cfg.project.seed)

    # Force Q-learning for fast sweeps
    import copy as _copy
    base_raw: dict = _copy.deepcopy(cfg._raw if hasattr(cfg, "_raw") else {})

    params_to_sweep = param_names or list(SWEEP_PARAMS.keys())
    all_results: dict[str, Any] = {}

    logger.setLevel(logging.INFO)
    logger.info("Starting sensitivity analysis over %d parameters …", len(params_to_sweep))
    t_global = time.perf_counter()

    for param_name in params_to_sweep:
        if param_name not in SWEEP_PARAMS:
            logger.warning("Unknown parameter '%s' — skipping.", param_name)
            continue

        spec = SWEEP_PARAMS[param_name]
        values = spec["values"]
        logger.info("Sweeping '%s' over %d values …", param_name, len(values))

        sweep_rows: list[dict] = []
        t_param = time.perf_counter()

        for val in values:
            # Build a fresh cfg with overridden value
            overrides: dict = {}
            path = spec["path"]
            # Build nested override dict
            d = overrides
            for key in path[:-1]:
                d = d.setdefault(key, {})
            d[path[-1]] = val

            # Override agent type to q_learning for speed
            overrides.setdefault("agent", {})["type"] = "q_learning"
            overrides.setdefault("training", {})["n_episodes"] = n_episodes
            overrides.setdefault("mlflow", {})["enabled"] = False

            try:
                trial_cfg = load_config(cfg_path, overrides)
                metrics = run_quick_eval(trial_cfg, n_episodes=n_episodes)
            except Exception as exc:
                logger.warning("Error at %s=%s: %s", param_name, val, exc)
                metrics = {"mean_reward": np.nan, "mean_service_level": np.nan}

            row = {"param_value": val, **metrics}
            sweep_rows.append(row)
            logger.info("  %s=%-8s  reward=%.1f  svc=%.2f",
                        param_name, val, metrics.get("mean_reward", 0),
                        metrics.get("mean_service_level", 0))

        elapsed_param = time.perf_counter() - t_param
        all_results[param_name] = {
            "label": spec["label"],
            "values": values,
            "sweep": sweep_rows,
            "elapsed_sec": round(elapsed_param, 1),
        }

    # ── Compute sensitivity scores ──────────────────────────────────────
    sensitivity_scores: dict[str, float] = {}
    for param_name, res in all_results.items():
        rewards = [r.get("mean_reward", 0) for r in res["sweep"]
                   if not np.isnan(r.get("mean_reward", np.nan))]
        if rewards:
            sensitivity_scores[param_name] = float(np.ptp(rewards))  # peak-to-peak range

    top_sensitive = sorted(sensitivity_scores, key=sensitivity_scores.get, reverse=True)

    elapsed_total = time.perf_counter() - t_global
    report = {
        "parameters_swept": params_to_sweep,
        "n_episodes_per_trial": n_episodes,
        "results": all_results,
        "sensitivity_scores": sensitivity_scores,
        "top_sensitive_params": top_sensitive,
        "total_elapsed_sec": round(elapsed_total, 1),
    }

    out_path = results_dir / "sensitivity_results.json"
    with out_path.open("w") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Sensitivity results saved → %s  (%.0fs total)", out_path, elapsed_total)

    # ── Attempt plotting ────────────────────────────────────────────────
    try:
        from utils.viz_advanced import plot_sensitivity_tornado, plot_sensitivity_heatmap
        plot_sensitivity_tornado(
            sensitivity_scores,
            SWEEP_PARAMS,
            save_path=results_dir / "sensitivity_tornado.png",
        )
        plot_sensitivity_heatmap(
            all_results,
            save_path=results_dir / "sensitivity_heatmap.png",
        )
        logger.info("Sensitivity plots saved to %s", results_dir)
    except Exception as exc:
        logger.warning("Could not create sensitivity plots: %s", exc)

    return report


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sensitivity analysis for RL inventory agent")
    p.add_argument("--config", default=None, help="YAML config path")
    p.add_argument(
        "--params", nargs="+", default=None,
        help=f"Parameters to sweep (default: all). Choices: {list(SWEEP_PARAMS.keys())}",
    )
    p.add_argument("--episodes", type=int, default=150, help="Training episodes per trial")
    p.add_argument("--results-dir", default="results", help="Output directory")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = run_sensitivity_analysis(
        cfg_path=args.config,
        param_names=args.params,
        n_episodes=args.episodes,
        results_dir=args.results_dir,
    )
    print(f"\n{'='*60}")
    print("TOP SENSITIVE PARAMETERS:")
    for i, name in enumerate(report["top_sensitive_params"][:5], 1):
        score = report["sensitivity_scores"][name]
        print(f"  {i}. {name:30s}  reward range = {score:.1f}")
    print(f"{'='*60}")
    print(f"Full results: results/sensitivity_results.json")
