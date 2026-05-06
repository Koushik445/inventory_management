"""
evaluation/evaluator.py
========================
Comprehensive RL agent evaluator.  Loads a saved policy, runs rollouts,
and produces a full metrics bundle (reward, service-level, cost components,
per-step traces) for downstream analysis and visualization.

Usage
-----
    from evaluation.evaluator import RLEvaluator
    evaluator = RLEvaluator(cfg, agent_type="dqn")
    results = evaluator.evaluate(model_dir="models/best", n_episodes=50)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import load_config
from environment import InventoryEnv
from agent import QLearningAgent, DQNAgent

logger = logging.getLogger(__name__)


class RLEvaluator:
    """
    Evaluate a saved RL policy over multiple rollout episodes.

    Produces:
    - Reward statistics (mean, std, min, max, percentiles)
    - Service-level statistics
    - Per-cost-component breakdown
    - Per-step inventory / demand / order traces (first episode)
    - Action-frequency histogram
    """

    def __init__(self, cfg, agent_type: str | None = None) -> None:
        self.cfg = cfg
        self.agent_type = (agent_type or cfg.agent.type).lower()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def evaluate(
        self,
        model_dir: str | Path,
        n_episodes: int = 50,
        render: bool = False,
        seed_offset: int = 200,
    ) -> dict[str, Any]:
        """
        Load ``model_dir`` and evaluate the policy for ``n_episodes`` episodes.

        Returns
        -------
        dict — rich metrics bundle
        """
        model_dir = Path(model_dir)
        env = InventoryEnv(self.cfg, seed=self.cfg.project.seed + seed_offset)

        agent = self._load_agent(model_dir, env)
        logger.info(
            "Evaluating %s from '%s' over %d episodes …",
            self.agent_type.upper(), model_dir, n_episodes,
        )

        t0 = time.perf_counter()

        all_rewards: list[float] = []
        all_service: list[float] = []
        all_holding: list[float] = []
        all_shortage: list[float] = []
        all_ordering: list[float] = []
        all_revenue: list[float] = []
        action_counts = np.zeros(env.action_space_size(), dtype=int)

        # Trace from the very first episode
        trace_inv: list[int] = []
        trace_dem: list[int] = []
        trace_ord: list[int] = []
        trace_reward: list[float] = []

        for ep in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0.0
            terminated = False
            ep_trace_inv, ep_trace_dem, ep_trace_ord, ep_trace_rew = [], [], [], []

            while not terminated:
                action_idx = self._select_action(agent, state)
                next_state, reward, terminated, _, info = env.step(action_idx)

                action_counts[action_idx] += 1
                ep_trace_inv.append(info["inventory"])
                ep_trace_dem.append(info["demand"])
                ep_trace_ord.append(info["order_qty"])
                ep_trace_rew.append(reward)

                total_reward += reward
                state = next_state
                if render:
                    env.render()

            metrics_summary = env.metrics.summary()
            all_rewards.append(total_reward)
            all_service.append(env.metrics.avg_service_level)
            all_holding.append(metrics_summary.get("total_holding_cost", 0))
            all_shortage.append(metrics_summary.get("total_shortage_cost", 0))
            all_ordering.append(metrics_summary.get("total_ordering_cost", 0))
            all_revenue.append(metrics_summary.get("total_revenue", 0))

            if ep == 0:
                trace_inv, trace_dem = ep_trace_inv, ep_trace_dem
                trace_ord, trace_reward = ep_trace_ord, ep_trace_rew

        elapsed = time.perf_counter() - t0

        results = self._build_results(
            model_dir=model_dir,
            n_episodes=n_episodes,
            all_rewards=all_rewards,
            all_service=all_service,
            all_holding=all_holding,
            all_shortage=all_shortage,
            all_ordering=all_ordering,
            all_revenue=all_revenue,
            action_counts=action_counts,
            trace_inv=trace_inv,
            trace_dem=trace_dem,
            trace_ord=trace_ord,
            trace_reward=trace_reward,
            elapsed=elapsed,
        )

        logger.info(
            "Evaluation complete in %.1fs | mean_reward=%.1f ± %.1f | service=%.2f",
            elapsed,
            results["mean_reward"],
            results["std_reward"],
            results["mean_service_level"],
        )
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_agent(self, model_dir: Path, env):
        if self.agent_type == "dqn":
            # Infer state_dim from env reset
            state, _ = env.reset()
            state_dim = int(state.shape[0]) if hasattr(state, "shape") else len(state)
            agent = DQNAgent(
                state_dim=state_dim,
                n_actions=env.action_space_size(),
                agent_cfg=self.cfg.agent,
                device="cpu",
                seed=self.cfg.project.seed,
            )
        else:
            agent = QLearningAgent(
                n_actions=env.action_space_size(),
                agent_cfg=self.cfg.agent,
                seed=self.cfg.project.seed,
            )
        agent.load(str(model_dir))
        return agent

    def _select_action(self, agent, state) -> int:
        if self.agent_type == "dqn":
            state_vec = np.array(state, dtype=np.float32)
            return int(agent.select_action(state_vec, training=False))
        return int(agent.select_action(state, training=False))

    def _build_results(
        self,
        model_dir: Path,
        n_episodes: int,
        all_rewards: list[float],
        all_service: list[float],
        all_holding: list[float],
        all_shortage: list[float],
        all_ordering: list[float],
        all_revenue: list[float],
        action_counts: np.ndarray,
        trace_inv: list,
        trace_dem: list,
        trace_ord: list,
        trace_reward: list,
        elapsed: float,
    ) -> dict[str, Any]:
        r = np.array(all_rewards)
        s = np.array(all_service)
        return {
            # Identity
            "model_dir": str(model_dir),
            "agent_type": self.agent_type,
            "n_episodes": n_episodes,
            "eval_time_sec": round(elapsed, 2),
            # Reward stats
            "mean_reward": float(np.mean(r)),
            "std_reward": float(np.std(r)),
            "min_reward": float(np.min(r)),
            "max_reward": float(np.max(r)),
            "p25_reward": float(np.percentile(r, 25)),
            "p50_reward": float(np.percentile(r, 50)),
            "p75_reward": float(np.percentile(r, 75)),
            # Service level
            "mean_service_level": float(np.mean(s)),
            "std_service_level": float(np.std(s)),
            "min_service_level": float(np.min(s)),
            # Cost components (mean per episode)
            "mean_holding_cost": float(np.mean(all_holding)),
            "mean_shortage_cost": float(np.mean(all_shortage)),
            "mean_ordering_cost": float(np.mean(all_ordering)),
            "mean_revenue": float(np.mean(all_revenue)),
            "mean_profit": float(np.mean(all_revenue) - np.mean(all_holding)
                                 - np.mean(all_shortage) - np.mean(all_ordering)),
            # Action distribution
            "action_counts": action_counts.tolist(),
            "action_frequencies": (action_counts / max(action_counts.sum(), 1)).tolist(),
            # Episode traces (first episode)
            "trace_inventory": trace_inv,
            "trace_demand": trace_dem,
            "trace_orders": trace_ord,
            "trace_step_rewards": trace_reward,
        }

    def save(self, results: dict, out_path: str | Path) -> None:
        """Persist results dict as JSON."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Strip large traces for JSON (keep them available in memory)
        compact = {k: v for k, v in results.items()
                   if k not in ("trace_inventory", "trace_demand",
                                "trace_orders", "trace_step_rewards")}
        with out_path.open("w") as fh:
            json.dump(compact, fh, indent=2)
        logger.info("Evaluation results saved → %s", out_path)
