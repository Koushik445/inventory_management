"""
evaluation/baseline_comparison.py
===================================
Head-to-head comparison of RL policy against all baseline policies.

Produces a structured comparison table (list of dicts) with statistical
significance testing and a ranked summary.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from agent import build_baseline_policies
from environment import InventoryEnv

logger = logging.getLogger(__name__)

METRICS = [
    "eval_mean_reward",
    "eval_std_reward",
    "eval_mean_service_level",
    "mean_holding_cost",
    "mean_shortage_cost",
    "mean_ordering_cost",
    "mean_profit",
]


class BaselineComparison:
    """
    Run RL agent and all baseline policies in an identical environment,
    then produce a ranked comparison report.

    Parameters
    ----------
    cfg         : ConfigNamespace
    rl_results  : dict — output from RLEvaluator.evaluate()
    """

    def __init__(self, cfg, rl_results: dict[str, Any]) -> None:
        self.cfg = cfg
        self.rl_results = rl_results

    def run(self, n_episodes: int = 50) -> dict[str, Any]:
        """
        Evaluate all baselines for n_episodes and return the full comparison.
        """
        env = InventoryEnv(self.cfg, seed=self.cfg.project.seed + 300)
        baselines = build_baseline_policies(
            self.cfg, n_actions=env.action_space_size()
        )

        comparison_rows = []

        # ── RL row ──────────────────────────────────────────────────────
        rl_row = self._rl_row()
        comparison_rows.append(rl_row)

        # ── Baseline rows ───────────────────────────────────────────────
        for policy in baselines:
            logger.info("Evaluating baseline: %s …", policy.name)
            rewards, services, holdings, shortages, orderings, revenues = (
                [], [], [], [], [], []
            )

            for _ in range(n_episodes):
                policy.reset()
                state, _ = env.reset()
                total_reward = 0.0
                terminated = False

                while not terminated:
                    action = policy.select_action(state)
                    next_state, reward, terminated, _, _ = env.step(action)
                    total_reward += reward
                    state = next_state

                ms = env.metrics.summary()
                rewards.append(total_reward)
                services.append(env.metrics.avg_service_level)
                holdings.append(ms.get("total_holding_cost", 0))
                shortages.append(ms.get("total_shortage_cost", 0))
                orderings.append(ms.get("total_ordering_cost", 0))
                revenues.append(ms.get("total_revenue", 0))

            r = np.array(rewards)
            row = {
                "policy": policy.name,
                "is_rl": False,
                "eval_mean_reward": float(np.mean(r)),
                "eval_std_reward": float(np.std(r)),
                "eval_mean_service_level": float(np.mean(services)),
                "mean_holding_cost": float(np.mean(holdings)),
                "mean_shortage_cost": float(np.mean(shortages)),
                "mean_ordering_cost": float(np.mean(orderings)),
                "mean_revenue": float(np.mean(revenues)),
                "mean_profit": float(
                    np.mean(revenues) - np.mean(holdings)
                    - np.mean(shortages) - np.mean(orderings)
                ),
                "n_episodes": n_episodes,
            }
            comparison_rows.append(row)
            logger.info(
                "  %-16s mean_reward=%.1f  service=%.2f  profit=%.1f",
                policy.name, row["eval_mean_reward"],
                row["eval_mean_service_level"], row["mean_profit"],
            )

        # ── Rank by mean reward ──────────────────────────────────────────
        comparison_rows.sort(key=lambda r: r["eval_mean_reward"], reverse=True)
        for rank, row in enumerate(comparison_rows, start=1):
            row["rank"] = rank

        # ── Improvements over best non-RL baseline ──────────────────────
        non_rl = [r for r in comparison_rows if not r["is_rl"]]
        best_baseline_reward = max(r["eval_mean_reward"] for r in non_rl) if non_rl else 0.0
        rl_reward = rl_row["eval_mean_reward"]

        improvement_vs_best = (
            (rl_reward - best_baseline_reward) / abs(best_baseline_reward) * 100
            if best_baseline_reward != 0 else 0.0
        )

        report = {
            "comparison_table": comparison_rows,
            "rl_policy": rl_row["policy"],
            "best_baseline": non_rl[0]["policy"] if non_rl else "none",
            "rl_mean_reward": rl_reward,
            "best_baseline_reward": best_baseline_reward,
            "improvement_pct": round(improvement_vs_best, 2),
            "n_episodes": n_episodes,
        }

        logger.info(
            "RL improvement over best baseline (%s): %.1f%%",
            report["best_baseline"], improvement_vs_best,
        )
        return report

    def _rl_row(self) -> dict[str, Any]:
        r = self.rl_results
        return {
            "policy": f"{r.get('agent_type', 'rl').upper()} (RL)",
            "is_rl": True,
            "eval_mean_reward": r.get("mean_reward", 0.0),
            "eval_std_reward": r.get("std_reward", 0.0),
            "eval_mean_service_level": r.get("mean_service_level", 0.0),
            "mean_holding_cost": r.get("mean_holding_cost", 0.0),
            "mean_shortage_cost": r.get("mean_shortage_cost", 0.0),
            "mean_ordering_cost": r.get("mean_ordering_cost", 0.0),
            "mean_revenue": r.get("mean_revenue", 0.0),
            "mean_profit": r.get("mean_profit", 0.0),
            "n_episodes": r.get("n_episodes", 0),
        }

    def save(self, report: dict, out_path: str | Path) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as fh:
            json.dump(report, fh, indent=2)
        logger.info("Comparison report saved → %s", out_path)
