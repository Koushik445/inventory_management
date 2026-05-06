"""
evaluation/report_generator.py
================================
Assemble the full evaluation report from evaluator + comparison outputs
and write it to disk in multiple formats (JSON summary, CSV table, Markdown).
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class EvaluationReportGenerator:
    """
    Combine RL evaluation and baseline comparison into one unified report.

    Parameters
    ----------
    results_dir : path — output directory
    """

    def __init__(self, results_dir: str | Path = "results") -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        rl_results: dict[str, Any],
        comparison: dict[str, Any],
        sensitivity_results: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Build and save the full evaluation report.

        Returns
        -------
        dict — the assembled report
        """
        report = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "rl_evaluation": rl_results,
            "baseline_comparison": comparison,
            "sensitivity_analysis": sensitivity_results or {},
            "executive_summary": self._executive_summary(rl_results, comparison),
        }

        # 1. Full JSON report
        json_path = self.results_dir / "full_evaluation_report.json"
        with json_path.open("w") as fh:
            # Drop large traces from JSON report
            clean = self._strip_traces(report)
            json.dump(clean, fh, indent=2)
        logger.info("Full report saved → %s", json_path)

        # 2. Comparison CSV
        csv_path = self._write_comparison_csv(comparison)

        # 3. Markdown summary
        md_path = self._write_markdown(report)

        logger.info("Report package: JSON=%s  CSV=%s  MD=%s", json_path, csv_path, md_path)
        return report

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _executive_summary(
        self, rl: dict, comp: dict
    ) -> dict[str, Any]:
        return {
            "rl_agent": rl.get("agent_type", "unknown").upper(),
            "n_eval_episodes": rl.get("n_episodes", 0),
            "rl_mean_reward": round(rl.get("mean_reward", 0), 2),
            "rl_std_reward": round(rl.get("std_reward", 0), 2),
            "rl_service_level": round(rl.get("mean_service_level", 0), 4),
            "rl_mean_profit": round(rl.get("mean_profit", 0), 2),
            "best_baseline": comp.get("best_baseline", "N/A"),
            "best_baseline_reward": round(comp.get("best_baseline_reward", 0), 2),
            "improvement_over_best_baseline_pct": comp.get("improvement_pct", 0.0),
            "rl_rank": next(
                (r["rank"] for r in comp.get("comparison_table", []) if r.get("is_rl")),
                "N/A",
            ),
        }

    def _write_comparison_csv(self, comparison: dict) -> Path:
        rows = comparison.get("comparison_table", [])
        if not rows:
            return self.results_dir / "comparison_table.csv"

        path = self.results_dir / "comparison_table.csv"
        fieldnames = [k for k in rows[0].keys() if k not in ("is_rl",)]

        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        logger.info("Comparison CSV saved → %s  (%d rows)", path, len(rows))
        return path

    def _write_markdown(self, report: dict) -> Path:
        es = report["executive_summary"]
        comp = report["baseline_comparison"]
        rows = comp.get("comparison_table", [])

        lines = [
            "# RL Inventory Optimization — Evaluation Report",
            f"\n**Generated:** {report['generated_at']}",
            "\n## Executive Summary",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| RL Agent | {es['rl_agent']} |",
            f"| Eval Episodes | {es['n_eval_episodes']} |",
            f"| Mean Reward | {es['rl_mean_reward']:,.1f} ± {es['rl_std_reward']:,.1f} |",
            f"| Service Level | {es['rl_service_level']:.1%} |",
            f"| Mean Profit | ${es['rl_mean_profit']:,.1f} |",
            f"| Best Baseline | {es['best_baseline']} ({es['best_baseline_reward']:,.1f}) |",
            f"| Improvement vs Best Baseline | {es['improvement_over_best_baseline_pct']:+.1f}% |",
            f"| Overall Rank | {es['rl_rank']} of {len(rows)} |",
            "\n## Policy Comparison Table",
            "| Rank | Policy | Mean Reward | Service Level | Mean Profit |",
            "|------|--------|------------|--------------|------------|",
        ]

        for row in rows:
            tag = " 🤖" if row.get("is_rl") else ""
            lines.append(
                f"| {row.get('rank','?')} | {row['policy']}{tag} "
                f"| {row['eval_mean_reward']:,.1f} "
                f"| {row['eval_mean_service_level']:.1%} "
                f"| ${row['mean_profit']:,.1f} |"
            )

        # Sensitivity section
        sens = report.get("sensitivity_analysis", {})
        if sens:
            lines += ["\n## Sensitivity Analysis", "See `sensitivity_results.json` for full details."]
            top = sens.get("top_sensitive_params", [])
            if top:
                lines.append("\n**Most sensitive parameters:**")
                for p in top[:5]:
                    lines.append(f"- `{p}`")

        md_path = self.results_dir / "evaluation_report.md"
        md_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Markdown report saved → %s", md_path)
        return md_path

    @staticmethod
    def _strip_traces(report: dict) -> dict:
        """Remove large trace arrays to keep JSON clean."""
        import copy
        r = copy.deepcopy(report)
        rl_eval = r.get("rl_evaluation", {})
        for key in ("trace_inventory", "trace_demand", "trace_orders", "trace_step_rewards"):
            rl_eval.pop(key, None)
        return r
