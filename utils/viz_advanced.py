"""
utils/viz_advanced.py
======================
Advanced visualizations for Phase 3: sensitivity analysis, RL vs baseline
comparison charts, cost-breakdown radar, and action-distribution plots.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.patches import FancyBboxPatch
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    logger.warning("matplotlib not found — advanced plots will be skipped.")


def _require_mpl(fn):
    def wrapper(*args, **kwargs):
        if not _HAS_MPL:
            logger.warning("Skipping %s — matplotlib unavailable.", fn.__name__)
            return None
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


# ── Color palette ───────────────────────────────────────────────────────────
PALETTE = {
    "rl": "#2196F3",          # blue for RL
    "random": "#F44336",      # red for random
    "eoq": "#FF9800",         # orange for EOQ
    "fixed_order": "#9C27B0", # purple for fixed
    "positive": "#4CAF50",    # green
    "negative": "#F44336",    # red
    "neutral": "#9E9E9E",     # grey
}

POLICY_COLORS = {
    "DQN (RL)": PALETTE["rl"],
    "Q_LEARNING (RL)": PALETTE["rl"],
    "random": PALETTE["random"],
    "eoq": PALETTE["eoq"],
    "fixed_order": PALETTE["fixed_order"],
}

_DEFAULT_COLOR = "#607D8B"


def _policy_color(name: str) -> str:
    for key, col in POLICY_COLORS.items():
        if key.lower() in name.lower():
            return col
    return _DEFAULT_COLOR


# ---------------------------------------------------------------------------
# 1. Tornado chart — sensitivity analysis
# ---------------------------------------------------------------------------

@_require_mpl
def plot_sensitivity_tornado(
    sensitivity_scores: dict[str, float],
    sweep_params: dict[str, dict],
    save_path: str | Path | None = None,
    top_n: int = 8,
) -> "plt.Figure":
    """Horizontal bar (tornado) chart ranking parameters by impact on reward."""
    items = sorted(sensitivity_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    if not items:
        return None

    names = [sweep_params[k]["label"] if k in sweep_params else k for k, _ in items]
    scores = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.7 + 1.5)))
    colors = [PALETTE["positive"] if s > np.median(scores) else PALETTE["neutral"]
              for s in scores]
    bars = ax.barh(names, scores, color=colors, edgecolor="white", height=0.6)

    for bar, val in zip(bars, scores):
        ax.text(
            bar.get_width() + max(scores) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}",
            va="center", fontsize=9,
        )

    ax.set_xlabel("Reward Range (max − min across sweep)", fontsize=11)
    ax.set_title("Parameter Sensitivity — Tornado Chart", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Tornado chart saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 2. Sensitivity heatmap — param value vs metric
# ---------------------------------------------------------------------------

@_require_mpl
def plot_sensitivity_heatmap(
    all_results: dict[str, Any],
    metric: str = "mean_reward",
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Heatmap of metric values across swept parameter values."""
    params = list(all_results.keys())
    if not params:
        return None

    # Normalise each row to [0, 1] for visual comparison
    rows, row_labels = [], []
    val_labels = []

    for p in params:
        res = all_results[p]
        values = [r.get(metric, 0) for r in res.get("sweep", [])]
        if not values:
            continue
        norm = np.array(values, dtype=float)
        rng = np.ptp(norm)
        norm = (norm - norm.min()) / rng if rng > 1e-9 else np.zeros_like(norm)
        rows.append(norm)
        row_labels.append(res.get("label", p))
        if not val_labels:
            val_labels = [str(v) for v in res.get("values", [])]

    if not rows:
        return None

    # Pad rows to same length
    max_len = max(len(r) for r in rows)
    matrix = np.full((len(rows), max_len), np.nan)
    for i, row in enumerate(rows):
        matrix[i, :len(row)] = row

    fig, ax = plt.subplots(figsize=(max(8, max_len * 1.5), max(4, len(rows) * 0.7 + 1.5)))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(max_len))
    ax.set_xticklabels(val_labels if len(val_labels) == max_len else
                       [f"v{i+1}" for i in range(max_len)], fontsize=9)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9)

    # Annotate cells with normalised value
    for i in range(len(rows)):
        for j in range(max_len):
            val = matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color="black")

    fig.colorbar(im, ax=ax, label="Normalised reward (0=worst, 1=best)", shrink=0.7)
    ax.set_xlabel("Parameter Value Index", fontsize=11)
    ax.set_title(
        f"Sensitivity Heatmap — Normalised {metric.replace('_', ' ').title()}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Sensitivity heatmap saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 3. RL vs Baseline bar chart
# ---------------------------------------------------------------------------

@_require_mpl
def plot_comparison_bar(
    comparison_rows: list[dict],
    metric: str = "eval_mean_reward",
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Grouped bar chart comparing RL vs baselines across a metric."""
    if not comparison_rows:
        return None

    names = [r["policy"] for r in comparison_rows]
    values = [r.get(metric, 0) for r in comparison_rows]
    colors = [_policy_color(n) for n in names]

    fig, ax = plt.subplots(figsize=(max(7, len(names) * 2), 5))
    bars = ax.bar(names, values, color=colors, width=0.55, edgecolor="white", linewidth=1.2)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + abs(max(values)) * 0.01,
            f"{val:,.0f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
    ax.set_title(
        f"Policy Comparison — {metric.replace('_', ' ').title()}",
        fontsize=13, fontweight="bold",
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Comparison bar chart saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 4. Multi-metric comparison (radar / spider)
# ---------------------------------------------------------------------------

@_require_mpl
def plot_comparison_radar(
    comparison_rows: list[dict],
    metrics: list[str] | None = None,
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Radar chart comparing policies across multiple normalised metrics."""
    if not comparison_rows:
        return None

    if metrics is None:
        metrics = [
            "eval_mean_reward", "eval_mean_service_level",
            "mean_profit", "mean_revenue",
        ]
    metrics = [m for m in metrics if any(m in r for r in comparison_rows)]
    if len(metrics) < 3:
        return None

    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    # Normalise each metric to [0, 1]
    norm_data: dict[str, list[float]] = {}
    for m in metrics:
        vals = [r.get(m, 0) for r in comparison_rows]
        lo, hi = min(vals), max(vals)
        rng = hi - lo if hi != lo else 1e-9
        norm_data[m] = [(v - lo) / rng for v in vals]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    labels = [m.replace("eval_", "").replace("_", "\n").title() for m in metrics]

    for i, row in enumerate(comparison_rows):
        values_norm = [norm_data[m][i] for m in metrics]
        values_norm += values_norm[:1]
        color = _policy_color(row["policy"])
        ax.plot(angles, values_norm, color=color, linewidth=2,
                linestyle="solid", label=row["policy"])
        ax.fill(angles, values_norm, color=color, alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_title("Multi-Metric Radar Comparison\n(normalised per metric)",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Radar chart saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 5. Cost breakdown stacked bar
# ---------------------------------------------------------------------------

@_require_mpl
def plot_cost_breakdown(
    comparison_rows: list[dict],
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Stacked bar chart of cost/revenue components per policy."""
    if not comparison_rows:
        return None

    policies = [r["policy"] for r in comparison_rows]
    holding = [r.get("mean_holding_cost", 0) for r in comparison_rows]
    shortage = [r.get("mean_shortage_cost", 0) for r in comparison_rows]
    ordering = [r.get("mean_ordering_cost", 0) for r in comparison_rows]
    revenue = [r.get("mean_revenue", 0) for r in comparison_rows]

    x = np.arange(len(policies))
    width = 0.45

    fig, ax = plt.subplots(figsize=(max(8, len(policies) * 2), 6))

    # Cost bars (negative = costs)
    ax.bar(x - width / 2, [-h for h in holding], width,
           label="Holding Cost", color="#FF7043", alpha=0.85)
    ax.bar(x - width / 2, [-s for s in shortage], width,
           bottom=[-h for h in holding],
           label="Shortage Cost", color="#EF5350", alpha=0.85)
    ax.bar(x - width / 2, [-o for o in ordering], width,
           bottom=[-(h + s) for h, s in zip(holding, shortage)],
           label="Ordering Cost", color="#AB47BC", alpha=0.85)

    # Revenue bars (positive)
    ax.bar(x + width / 2, revenue, width,
           label="Revenue", color="#66BB6A", alpha=0.85)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=15, ha="right")
    ax.set_ylabel("$ per episode (mean)", fontsize=11)
    ax.set_title("Cost & Revenue Breakdown by Policy",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Cost breakdown chart saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 6. Action frequency distribution
# ---------------------------------------------------------------------------

@_require_mpl
def plot_action_distribution(
    action_frequencies: list[float],
    action_labels: list[str] | None = None,
    policy_name: str = "RL Agent",
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Bar chart of how often each order action is taken."""
    n = len(action_frequencies)
    if action_labels is None:
        action_labels = [f"Action {i}" for i in range(n)]

    fig, ax = plt.subplots(figsize=(max(6, n * 1.2), 4))
    colors = plt.cm.Blues(np.linspace(0.35, 0.85, n))
    bars = ax.bar(action_labels, action_frequencies, color=colors, edgecolor="white")

    for bar, freq in zip(bars, action_frequencies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{freq:.1%}",
            ha="center", va="bottom", fontsize=9,
        )

    ax.set_ylabel("Selection Frequency", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_title(f"Action Distribution — {policy_name}",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(action_frequencies) * 1.15)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Action distribution saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 7. Reward distribution box-plot
# ---------------------------------------------------------------------------

@_require_mpl
def plot_reward_distributions(
    policies_rewards: dict[str, list[float]],
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Box-plot of reward distributions across multiple policies."""
    if not policies_rewards:
        return None

    labels = list(policies_rewards.keys())
    data = [policies_rewards[k] for k in labels]
    colors = [_policy_color(k) for k in labels]

    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 2), 5))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                    medianprops={"linewidth": 2, "color": "black"})

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Total Episode Reward", fontsize=11)
    ax.set_title("Reward Distribution by Policy",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Reward distribution plot saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# 8. Training convergence with confidence band
# ---------------------------------------------------------------------------

@_require_mpl
def plot_convergence_with_band(
    rewards: Sequence[float],
    window: int = 50,
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Reward curve with rolling mean ± std shaded band."""
    rewards = np.array(rewards, dtype=float)
    episodes = np.arange(1, len(rewards) + 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(episodes, rewards, alpha=0.2, color="#4C72B0", linewidth=0.6,
            label="Episode reward")

    if len(rewards) >= window:
        rm = np.convolve(rewards, np.ones(window) / window, mode="valid")
        # Rolling std
        rs = np.array([
            np.std(rewards[max(0, i - window):i]) for i in range(window, len(rewards) + 1)
        ])
        ep_smooth = np.arange(window, len(rewards) + 1)
        ax.plot(ep_smooth, rm, color="#C44E52", linewidth=2.0,
                label=f"Rolling mean (w={window})")
        ax.fill_between(ep_smooth, rm - rs, rm + rs,
                        color="#C44E52", alpha=0.15, label="±1 std band")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Training Convergence with Confidence Band",
                 fontsize=13, fontweight="bold")
    ax.legend(framealpha=0.7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Convergence plot saved → %s", save_path)

    return fig
