"""agent package — Phase 2: exposes both Q-learning and DQN agents."""

from .q_learning_agent import QLearningAgent, EpisodeRecord
from .q_table import QTable
from .exploration import ExplorationStrategy, build_exploration_strategy
from .dqn_agent import DQNAgent, QNetwork, DQNEpisodeRecord
from .replay_buffer import ReplayBuffer, Transition, TransitionBatch
from .epsilon_scheduler import EpsilonScheduler
from .baseline_policies import (
    BaselinePolicy,
    RandomPolicy,
    EOQPolicy,
    FixedOrderPolicy,
    build_baseline_policies,
)

__all__ = [
    # Q-learning (Phase 1)
    "QLearningAgent",
    "EpisodeRecord",
    "QTable",
    "ExplorationStrategy",
    "build_exploration_strategy",
    # DQN (Phase 2)
    "DQNAgent",
    "QNetwork",
    "DQNEpisodeRecord",
    "ReplayBuffer",
    "Transition",
    "TransitionBatch",
    "EpsilonScheduler",
    # Baselines
    "BaselinePolicy",
    "RandomPolicy",
    "EOQPolicy",
    "FixedOrderPolicy",
    "build_baseline_policies",
]
