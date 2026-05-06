"""
evaluate.py
============
Load a saved Q-learning agent and run a full evaluation with diagnostics.

Usage
-----
    python evaluate.py --model models/best
    python evaluate.py --model models/final --episodes 50 --render
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import load_config
from environment import InventoryEnv
from agent import QLearningAgent
from utils import (
    get_logger,
    setup_logging,
    set_global_seed,
    plot_episode_breakdown,
    plot_demand_vs_inventory,
    plot_q_value_heatmap,
)

logger = get_logger(__name__)


def evaluate(
    model_dir: str,
    cfg_path: str | None = None,
    n_episodes: int = 20,
    render: bool = False,
) -> dict:
    cfg = load_config(cfg_path)
    setup_logging(cfg.logging.level)
    set_global_seed(cfg.project.seed)

    env = InventoryEnv(cfg, seed=cfg.project.seed + 99)
    agent = QLearningAgent(
        n_actions=env.action_space_size(),
        agent_cfg=cfg.agent,
        seed=cfg.project.seed,
    )
    agent.load(model_dir)

    logger.info("Evaluating model from '%s' over %d episodes …", model_dir, n_episodes)

    all_rewards, all_service = [], []
    inventory_trace, demand_trace, order_trace = [], [], []

    for ep in range(n_episodes):
        state, _ = env.reset()
        total_reward = 0.0
        terminated = False
        ep_inv, ep_dem, ep_ord = [], [], []

        while not terminated:
            action_idx = agent.select_action(state, training=False)
            next_state, reward, terminated, _, info = env.step(action_idx)

            ep_inv.append(info["inventory"])
            ep_dem.append(info["demand"])
            ep_ord.append(info["order_qty"])

            total_reward += reward
            state = next_state

            if render:
                env.render()

        all_rewards.append(total_reward)
        all_service.append(env.metrics.avg_service_level)

        if ep == 0:
            # Keep traces from first episode for plotting
            inventory_trace, demand_trace, order_trace = ep_inv, ep_dem, ep_ord

    import numpy as np
    summary = {
        "model_dir": str(model_dir),
        "n_episodes": n_episodes,
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward": float(np.std(all_rewards)),
        "min_reward": float(np.min(all_rewards)),
        "max_reward": float(np.max(all_rewards)),
        "mean_service_level": float(np.mean(all_service)),
        "q_table_states": len(agent.q_table),
        "q_stats": agent.q_table.q_value_stats(),
    }

    logger.info("Evaluation complete:")
    for k, v in summary.items():
        logger.info("  %-28s %s", k, v)

    # ── Plots ──────────────────────────────────────────────────────────
    results_dir = Path(cfg.logging.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    plot_demand_vs_inventory(
        inventory_trace, demand_trace, order_trace,
        save_path=results_dir / "eval_inventory_trace.png",
    )

    plot_episode_breakdown(
        env.metrics.summary(),
        save_path=results_dir / "eval_episode_breakdown.png",
    )

    plot_q_value_heatmap(
        agent.q_table,
        action_idx=2,
        action_label=f"Order qty={cfg.environment.actions.order_quantities[2]}",
        save_path=results_dir / "eval_q_heatmap.png",
    )

    out_path = results_dir / "eval_summary.json"
    with out_path.open("w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Evaluation summary saved → %s", out_path)

    return summary


def _parse_args():
    p = argparse.ArgumentParser(description="Evaluate a saved RL inventory agent")
    p.add_argument("--model", required=True, help="Path to saved model directory")
    p.add_argument("--config", default=None, help="Path to YAML config")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--render", action="store_true", help="Print env state each step")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    evaluate(
        model_dir=args.model,
        cfg_path=args.config,
        n_episodes=args.episodes,
        render=args.render,
    )
