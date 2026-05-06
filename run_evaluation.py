"""
run_evaluation.py
==================
Full Phase 3 evaluation pipeline runner.

Runs in order:
  1. Load saved RL policy and evaluate
  2. Evaluate all baselines for comparison
  3. Generate visualizations
  4. Save full report (JSON + CSV + Markdown)

Usage
-----
    python run_evaluation.py --model models/best
    python run_evaluation.py --model models/final --agent dqn --episodes 50
    python run_evaluation.py --model models/best --no-comparison
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from config import load_config
from evaluation import RLEvaluator, BaselineComparison, EvaluationReportGenerator
from utils import setup_logging, set_global_seed, get_logger

logger = get_logger(__name__)


def run_evaluation(
    model_dir: str,
    agent_type: str | None = None,
    cfg_path: str | None = None,
    n_episodes: int = 50,
    run_comparison: bool = True,
    results_dir: str = "results",
) -> dict:
    """Full evaluation pipeline. Returns the assembled report dict."""
    cfg = load_config(cfg_path)
    setup_logging(level=cfg.logging.level, log_dir=cfg.logging.log_dir)
    set_global_seed(cfg.project.seed)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. RL Evaluation
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 1: Evaluating RL policy from '%s'", model_dir)
    logger.info("=" * 60)

    agent_type = agent_type or cfg.agent.type
    evaluator = RLEvaluator(cfg, agent_type=agent_type)
    rl_results = evaluator.evaluate(model_dir=model_dir, n_episodes=n_episodes)

    # Save RL results
    evaluator.save(rl_results, results_path / "rl_evaluation.json")

    # ------------------------------------------------------------------
    # 2. Baseline Comparison
    # ------------------------------------------------------------------
    comparison = {"comparison_table": [], "improvement_pct": 0.0, "best_baseline": "none"}

    if run_comparison:
        logger.info("=" * 60)
        logger.info("STEP 2: Running baseline policy comparison")
        logger.info("=" * 60)

        comp_runner = BaselineComparison(cfg, rl_results)
        comparison = comp_runner.run(n_episodes=n_episodes)
        comp_runner.save(comparison, results_path / "baseline_comparison.json")

    # ------------------------------------------------------------------
    # 3. Visualizations
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 3: Generating visualizations")
    logger.info("=" * 60)

    try:
        from utils.viz_advanced import (
            plot_comparison_bar,
            plot_comparison_radar,
            plot_cost_breakdown,
            plot_action_distribution,
            plot_reward_distributions,
            plot_convergence_with_band,
        )
        from utils.visualization import (
            plot_demand_vs_inventory,
            plot_episode_breakdown,
        )

        cfg_qtys = list(cfg.environment.actions.order_quantities)
        action_labels = [f"Order {q}" for q in cfg_qtys]

        if comparison.get("comparison_table"):
            rows = comparison["comparison_table"]

            plot_comparison_bar(
                rows, metric="eval_mean_reward",
                save_path=results_path / "comparison_reward_bar.png",
            )
            plot_comparison_bar(
                rows, metric="eval_mean_service_level",
                save_path=results_path / "comparison_service_bar.png",
            )
            plot_comparison_radar(
                rows,
                metrics=["eval_mean_reward", "eval_mean_service_level",
                         "mean_profit", "mean_revenue"],
                save_path=results_path / "comparison_radar.png",
            )
            plot_cost_breakdown(
                rows,
                save_path=results_path / "comparison_cost_breakdown.png",
            )

        plot_action_distribution(
            rl_results.get("action_frequencies", []),
            action_labels=action_labels,
            policy_name=f"{agent_type.upper()} Agent",
            save_path=results_path / "rl_action_distribution.png",
        )

        if rl_results.get("trace_inventory"):
            plot_demand_vs_inventory(
                rl_results["trace_inventory"],
                rl_results["trace_demand"],
                rl_results["trace_orders"],
                save_path=results_path / "rl_episode_trace.png",
            )

        logger.info("All visualization plots saved to %s", results_path)

    except Exception as exc:
        logger.warning("Visualization error (non-fatal): %s", exc)

    # ------------------------------------------------------------------
    # 4. Final Report
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STEP 4: Generating final evaluation report")
    logger.info("=" * 60)

    # Load sensitivity results if they exist
    sensitivity_results = None
    sens_path = results_path / "sensitivity_results.json"
    if sens_path.exists():
        with sens_path.open() as fh:
            sensitivity_results = json.load(fh)
        logger.info("Loaded sensitivity analysis from %s", sens_path)

    reporter = EvaluationReportGenerator(results_dir=results_path)
    report = reporter.generate(
        rl_results=rl_results,
        comparison=comparison,
        sensitivity_results=sensitivity_results,
    )

    # ------------------------------------------------------------------
    # 5. Print summary
    # ------------------------------------------------------------------
    es = report["executive_summary"]
    print("\n" + "=" * 65)
    print("  EVALUATION COMPLETE")
    print("=" * 65)
    print(f"  RL Agent           : {es['rl_agent']}")
    print(f"  Eval Episodes      : {es['n_eval_episodes']}")
    print(f"  Mean Reward        : {es['rl_mean_reward']:,.1f} ± {es['rl_std_reward']:,.1f}")
    print(f"  Service Level      : {es['rl_service_level']:.1%}")
    print(f"  Mean Profit        : ${es['rl_mean_profit']:,.1f}")
    print(f"  Best Baseline      : {es['best_baseline']} ({es['best_baseline_reward']:,.1f})")
    print(f"  RL Improvement     : {es['improvement_over_best_baseline_pct']:+.1f}% vs best baseline")
    print(f"  Overall Rank       : #{es['rl_rank']} of {len(comparison.get('comparison_table', []))}")
    print("=" * 65)
    print(f"  Outputs → {results_path}/")
    print(f"    full_evaluation_report.json")
    print(f"    comparison_table.csv")
    print(f"    evaluation_report.md")
    print(f"    comparison_*.png  (charts)")
    print("=" * 65 + "\n")

    return report


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full RL inventory evaluation pipeline")
    p.add_argument("--model", required=True, help="Path to saved model directory")
    p.add_argument("--agent", default=None, help="Agent type: dqn | q_learning")
    p.add_argument("--config", default=None, help="YAML config path")
    p.add_argument("--episodes", type=int, default=50, help="Eval episodes")
    p.add_argument("--no-comparison", action="store_true", help="Skip baseline comparison")
    p.add_argument("--results-dir", default="results", help="Output directory")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_evaluation(
        model_dir=args.model,
        agent_type=args.agent,
        cfg_path=args.config,
        n_episodes=args.episodes,
        run_comparison=not args.no_comparison,
        results_dir=args.results_dir,
    )
