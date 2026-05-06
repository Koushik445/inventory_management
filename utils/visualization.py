"""
utils/visualization.py
=======================
Plotting helpers for training diagnostics and policy analysis.

All functions are pure — they accept data, create matplotlib figures, and
either save to disk or return the figure object.  No global state is mutated.

Functions
---------
plot_training_rewards      — episode rewards + rolling mean
plot_service_levels        — fill-rate over training
plot_q_value_heatmap       — Q-values for a 2-D state slice
plot_episode_breakdown     — cost/revenue breakdown for one episode
plot_demand_vs_inventory   — inventory & demand time series for one rollout
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Lazy-import matplotlib so the package works without a display
try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend — safe in all envs
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    logger.warning("matplotlib not found — plots will be skipped.")


def _require_mpl(fn):
    """Decorator: skip function body and return None if matplotlib absent."""
    def wrapper(*args, **kwargs):
        if not _HAS_MPL:
            logger.warning("Skipping %s — matplotlib unavailable.", fn.__name__)
            return None
        return fn(*args, **kwargs)
    wrapper.__name__ = fn.__name__
    return wrapper


# ---------------------------------------------------------------------------
# Training reward curve
# ---------------------------------------------------------------------------

@_require_mpl
def plot_training_rewards(
    rewards: Sequence[float],
    window: int = 50,
    save_path: str | Path | None = None,
    title: str = "Training Reward Curve",
) -> "plt.Figure":
    """
    Plot per-episode rewards with a rolling-mean smoothing overlay.

    Parameters
    ----------
    rewards   : sequence of floats — one value per training episode
    window    : int  — rolling window size for smoothing
    save_path : path — if provided, figure is saved here (PNG)
    title     : str  — figure title
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    episodes = np.arange(1, len(rewards) + 1)

    ax.plot(episodes, rewards, alpha=0.35, color="#4C72B0", linewidth=0.8,
            label="Episode reward")

    if len(rewards) >= window:
        rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            np.arange(window, len(rewards) + 1),
            rolling,
            color="#C44E52",
            linewidth=2.0,
            label=f"Rolling mean (w={window})",
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(framealpha=0.7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("Plot saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# Service level curve
# ---------------------------------------------------------------------------

@_require_mpl
def plot_service_levels(
    service_levels: Sequence[float],
    target: float = 0.95,
    window: int = 50,
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """Plot fill-rate (service level) over training episodes."""
    fig, ax = plt.subplots(figsize=(12, 4))
    episodes = np.arange(1, len(service_levels) + 1)

    ax.plot(episodes, service_levels, alpha=0.35, color="#55A868",
            linewidth=0.8, label="Service level")

    if len(service_levels) >= window:
        rolling = np.convolve(service_levels, np.ones(window) / window, mode="valid")
        ax.plot(
            np.arange(window, len(service_levels) + 1),
            rolling,
            color="#8172B2",
            linewidth=2.0,
            label=f"Rolling mean (w={window})",
        )

    ax.axhline(target, color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"Target {target:.0%}")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Fill Rate")
    ax.set_title("Service Level over Training", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1.05)
    ax.legend(framealpha=0.7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("Plot saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# Episode cost/revenue breakdown
# ---------------------------------------------------------------------------

@_require_mpl
def plot_episode_breakdown(
    episode_metrics: dict,
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """
    Bar chart of cumulative cost and revenue components for one episode.

    Parameters
    ----------
    episode_metrics : dict — output of ``EpisodeMetrics.summary()``
    """
    keys = ["total_revenue", "total_holding_cost",
            "total_shortage_cost", "total_ordering_cost"]
    labels = ["Revenue", "Holding Cost", "Shortage Cost", "Ordering Cost"]
    colors = ["#55A868", "#C44E52", "#DD8452", "#4C72B0"]
    values = [episode_metrics.get(k, 0) for k in keys]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, values, color=colors, width=0.5, edgecolor="white")

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.01,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylabel("Cumulative Value ($)")
    ax.set_title("Episode Cost / Revenue Breakdown", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("Plot saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# Inventory & demand time series
# ---------------------------------------------------------------------------

@_require_mpl
def plot_demand_vs_inventory(
    inventory_series: Sequence[int],
    demand_series: Sequence[int],
    order_series: Sequence[int] | None = None,
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """
    Dual-axis plot of inventory levels (area) and demand (line) over time.
    Optionally overlays order quantities as stem markers.
    """
    t = np.arange(len(inventory_series))

    fig, ax1 = plt.subplots(figsize=(14, 5))

    ax1.fill_between(t, inventory_series, alpha=0.25, color="#4C72B0",
                     label="Inventory")
    ax1.plot(t, inventory_series, color="#4C72B0", linewidth=1.2)
    ax1.set_xlabel("Time Step (days)")
    ax1.set_ylabel("Inventory (units)", color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")

    ax2 = ax1.twinx()
    ax2.plot(t, demand_series, color="#C44E52", linewidth=1.4,
             alpha=0.8, label="Demand")
    ax2.set_ylabel("Demand (units)", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")

    if order_series is not None:
        order_arr = np.asarray(order_series)
        placed = np.where(order_arr > 0)[0]
        ax1.vlines(placed, 0, order_arr[placed], color="#55A868",
                   alpha=0.5, linewidth=1.0, label="Order placed")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", framealpha=0.7)

    ax1.set_title("Inventory vs Demand — Episode Rollout",
                  fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("Plot saved → %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# Q-value heatmap (2-D state slice)
# ---------------------------------------------------------------------------

@_require_mpl
def plot_q_value_heatmap(
    q_table,
    action_idx: int = 0,
    state_dim_x: int = 0,
    state_dim_y: int = 1,
    grid_size: int = 10,
    action_label: str = "Action 0",
    save_path: str | Path | None = None,
) -> "plt.Figure":
    """
    Render Q(s, a) as a 2-D heatmap by varying two state dimensions.

    All other state dimensions are held at their median bucket (grid_size//2).

    Parameters
    ----------
    q_table     : QTable — trained Q-table
    action_idx  : int    — which action to visualise
    state_dim_x : int    — state tuple index for x-axis
    state_dim_y : int    — state tuple index for y-axis
    grid_size   : int    — number of buckets per axis
    """
    # Determine state tuple length from first stored key (fallback: 5)
    sample_state = next(iter(q_table), None)
    n_dims = len(sample_state) if sample_state else 5
    mid = grid_size // 2

    grid = np.zeros((grid_size, grid_size))
    for xi in range(grid_size):
        for yi in range(grid_size):
            state = tuple(
                xi if d == state_dim_x
                else yi if d == state_dim_y
                else mid
                for d in range(n_dims)
            )
            grid[yi, xi] = q_table[state][action_idx]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="RdYlGn")
    fig.colorbar(im, ax=ax, label="Q-value")
    ax.set_xlabel(f"State dim {state_dim_x} (bucket)")
    ax.set_ylabel(f"State dim {state_dim_y} (bucket)")
    ax.set_title(
        f"Q-Value Heatmap — {action_label}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info("Plot saved → %s", save_path)

    return fig
