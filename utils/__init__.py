"""utils — Shared utilities package."""

from .logger import get_logger, setup_logging
from .metrics import EarlyStopper, MetricsTracker
from .seed import make_rng, set_global_seed
from .visualization import (
    plot_demand_vs_inventory,
    plot_episode_breakdown,
    plot_q_value_heatmap,
    plot_service_levels,
    plot_training_rewards,
)
# Phase 3 advanced visualizations (imported on demand to avoid hard dep)
try:
    from .viz_advanced import (
        plot_sensitivity_tornado,
        plot_sensitivity_heatmap,
        plot_comparison_bar,
        plot_comparison_radar,
        plot_cost_breakdown,
        plot_action_distribution,
        plot_reward_distributions,
        plot_convergence_with_band,
    )
    _ADV_VIZ = True
except Exception:  # noqa: BLE001
    _ADV_VIZ = False

__all__ = [
    "setup_logging",
    "get_logger",
    "MetricsTracker",
    "EarlyStopper",
    "set_global_seed",
    "make_rng",
    "plot_training_rewards",
    "plot_service_levels",
    "plot_episode_breakdown",
    "plot_demand_vs_inventory",
    "plot_q_value_heatmap",
    # Advanced (Phase 3)
    "plot_sensitivity_tornado",
    "plot_sensitivity_heatmap",
    "plot_comparison_bar",
    "plot_comparison_radar",
    "plot_cost_breakdown",
    "plot_action_distribution",
    "plot_reward_distributions",
    "plot_convergence_with_band",
]
