"""
train.py  (Phase 2 — DQN + MLflow)
====================================
Main training entry point.  Supports both Q-learning (Phase 1) and DQN
(Phase 2) agents, with optional MLflow experiment tracking.

Usage
-----
    python train.py                              # DQN + MLflow (default)
    python train.py --agent q_learning           # tabular Q-learning
    python train.py --no-mlflow                  # disable MLflow
    python train.py --episodes 500 --seed 7
    python train.py --lr 0.001 --gamma 0.99

The script:
1.  Loads configuration (with CLI overrides)
2.  Builds InventoryEnv and the configured agent
3.  Runs training loop with periodic evaluation
4.  Logs metrics / artifacts to MLflow (if enabled)
5.  Saves checkpoints and final summary
6.  Runs baseline policy comparison
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from config import load_config
from environment import InventoryEnv
from agent import (
    QLearningAgent,
    DQNAgent,
    build_baseline_policies,
)
from utils import (
    EarlyStopper,
    MetricsTracker,
    get_logger,
    set_global_seed,
    setup_logging,
    plot_training_rewards,
    plot_service_levels,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Optional MLflow import (graceful degradation)
# ---------------------------------------------------------------------------

def _try_import_mlflow():
    try:
        import mlflow
        return mlflow
    except ImportError:
        logger.warning(
            "MLflow not installed — tracking disabled. "
            "Install with: pip install mlflow"
        )
        return None


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def _build_agent(cfg, env, device: str = "cpu"):
    """Instantiate the correct agent based on cfg.agent.type."""
    agent_type = cfg.agent.type.lower()

    if agent_type == "dqn":
        # Determine continuous state dimension from env
        state_dim = _get_state_dim(env)
        return DQNAgent(
            state_dim=state_dim,
            n_actions=env.action_space_size(),
            agent_cfg=cfg.agent,
            device=device,
            seed=cfg.project.seed,
        )
    elif agent_type == "q_learning":
        return QLearningAgent(
            n_actions=env.action_space_size(),
            agent_cfg=cfg.agent,
            seed=cfg.project.seed,
        )
    else:
        raise ValueError(f"Unknown agent type '{agent_type}'. Choose: dqn, q_learning")


def _get_state_dim(env) -> int:
    """Return flat state vector dimension by probing the env."""
    import numpy as np
    state, _ = env.reset()
    if isinstance(state, np.ndarray):
        return int(state.shape[0])
    # Tabular tuple — length of the tuple
    return len(state)


# ---------------------------------------------------------------------------
# State → numpy vector helper
# ---------------------------------------------------------------------------

def _to_vec(state) -> "np.ndarray":
    import numpy as np
    if isinstance(state, np.ndarray):
        return state.astype(np.float32)
    return np.array(state, dtype=np.float32)


# ---------------------------------------------------------------------------
# Training loop — DQN
# ---------------------------------------------------------------------------

def _run_dqn_episode(agent: DQNAgent, env) -> tuple[float, int]:
    """Run one DQN training episode. Returns (total_reward, n_steps)."""
    state, _ = env.reset()
    state_vec = _to_vec(state)
    total_reward = 0.0
    n_steps = 0
    terminated = False

    while not terminated:
        action = agent.select_action(state_vec, training=True)
        next_state, reward, terminated, _, _ = env.step(action)
        next_vec = _to_vec(next_state)

        agent.store_transition(state_vec, action, reward, next_vec, terminated)
        agent.update()                  # may return None if buffer not ready

        state_vec = next_vec
        total_reward += reward
        n_steps += 1

    return total_reward, n_steps


# ---------------------------------------------------------------------------
# Training loop — Q-learning
# ---------------------------------------------------------------------------

def _run_ql_episode(agent: QLearningAgent, env) -> tuple[float, int]:
    """Run one tabular Q-learning episode."""
    state, _ = env.reset()
    total_reward = 0.0
    n_steps = 0
    terminated = False

    while not terminated:
        action = agent.select_action(state, training=True)
        next_state, reward, terminated, _, _ = env.step(action)
        agent.update(state, action, reward, next_state, terminated)
        state = next_state
        total_reward += reward
        n_steps += 1

    return total_reward, n_steps


# ---------------------------------------------------------------------------
# Main train function
# ---------------------------------------------------------------------------

def train(
    cfg_path: str | None = None,
    overrides: dict | None = None,
    use_mlflow: bool = True,
    device: str = "cpu",
) -> dict:
    """
    Full training pipeline.

    Parameters
    ----------
    cfg_path   : path to YAML config (None → default)
    overrides  : dict of config values to override
    use_mlflow : whether to enable MLflow tracking
    device     : torch device string for DQN ('cpu' | 'cuda')

    Returns
    -------
    dict — final training summary
    """
    # ------------------------------------------------------------------
    # 1. Configuration
    # ------------------------------------------------------------------
    cfg = load_config(cfg_path, overrides)
    setup_logging(level=cfg.logging.level, log_dir=cfg.logging.log_dir)
    set_global_seed(cfg.project.seed)

    logger.info("=" * 60)
    logger.info("  %s  v%s", cfg.project.name, cfg.project.version)
    logger.info("  Agent type : %s", cfg.agent.type)
    logger.info("=" * 60)

    mlflow = _try_import_mlflow() if (use_mlflow and cfg.mlflow.enabled) else None

    # ------------------------------------------------------------------
    # 2. Environment & Agent
    # ------------------------------------------------------------------
    env      = InventoryEnv(cfg, seed=cfg.project.seed)
    eval_env = InventoryEnv(cfg, seed=cfg.project.seed + 1)

    agent = _build_agent(cfg, env, device=device)
    is_dqn = isinstance(agent, DQNAgent)
    run_episode = _run_dqn_episode if is_dqn else _run_ql_episode

    logger.info("Action space size : %d actions", env.action_space_size())

    # ------------------------------------------------------------------
    # 3. Training infrastructure
    # ------------------------------------------------------------------
    train_cfg   = cfg.training
    models_dir  = Path(cfg.logging.models_dir)
    results_dir = Path(cfg.logging.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    tracker = MetricsTracker(
        window=train_cfg.eval_frequency,
        results_dir=cfg.logging.results_dir,
    )
    early_stopper = (
        EarlyStopper(
            patience=train_cfg.early_stopping.patience,
            min_delta=train_cfg.early_stopping.min_delta,
        )
        if train_cfg.early_stopping.enabled
        else None
    )

    best_eval_reward = float("-inf")
    training_start   = time.perf_counter()

    # ------------------------------------------------------------------
    # 4. MLflow run setup
    # ------------------------------------------------------------------
    mlflow_run = None
    if mlflow:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        mlflow.set_experiment(cfg.mlflow.experiment_name)
        mlflow_run = mlflow.start_run(
            tags=vars(cfg.mlflow.run_tags)
        )
        # Log hyperparameters
        params = {
            "agent_type":       cfg.agent.type,
            "n_episodes":       train_cfg.n_episodes,
            "discount_factor":  cfg.agent.discount_factor,
            "epsilon_start":    cfg.agent.exploration.epsilon_start,
            "epsilon_end":      cfg.agent.exploration.epsilon_end,
            "epsilon_decay":    cfg.agent.exploration.epsilon_decay,
            "seed":             cfg.project.seed,
            "episode_length":   cfg.environment.episode_length,
        }
        if is_dqn:
            params.update({
                "dqn_lr":            cfg.agent.dqn.learning_rate,
                "dqn_batch_size":    cfg.agent.dqn.batch_size,
                "dqn_hidden_dims":   str(list(cfg.agent.dqn.hidden_dims)),
                "target_update_freq": cfg.agent.dqn.target_update_freq,
                "buffer_capacity":   cfg.agent.dqn.replay_buffer.capacity,
            })
        else:
            params["q_learning_rate"] = cfg.agent.learning_rate

        mlflow.log_params(params)
        logger.info("MLflow run started: %s", mlflow_run.info.run_id)

    # ------------------------------------------------------------------
    # 5. Main training loop
    # ------------------------------------------------------------------
    try:
        for episode in range(1, train_cfg.n_episodes + 1):
            total_reward, n_steps = run_episode(agent, env)

            # Post-episode bookkeeping
            if is_dqn:
                record = agent.end_episode()
                record.total_reward  = total_reward
                record.service_level = env.metrics.avg_service_level
                epsilon = record.epsilon
            else:
                record = agent.end_episode()
                record.total_reward  = total_reward
                record.service_level = env.metrics.avg_service_level
                epsilon = record.exploration_info.get("epsilon", 0)

            tracker.record(record.to_dict())

            # MLflow per-step metrics
            if mlflow:
                mlflow.log_metrics({
                    "train_reward":   total_reward,
                    "service_level":  env.metrics.avg_service_level,
                    "epsilon":        epsilon,
                }, step=episode)

            # ── Periodic evaluation ───────────────────────────────────
            if episode % train_cfg.eval_frequency == 0:
                if is_dqn:
                    eval_metrics = agent.evaluate(eval_env, n_episodes=train_cfg.eval_episodes)
                else:
                    eval_metrics = agent.evaluate(eval_env, n_episodes=train_cfg.eval_episodes)

                eval_reward = eval_metrics["eval_mean_reward"]
                elapsed     = time.perf_counter() - training_start

                logger.info(
                    "[Ep %4d/%d] train=%.1f  eval=%.1f  svc=%.2f  ε=%.3f  elapsed=%.1fs",
                    episode, train_cfg.n_episodes, total_reward, eval_reward,
                    tracker.rolling_mean_service_level(), epsilon, elapsed,
                )

                if mlflow:
                    mlflow.log_metrics(
                        {f"eval_{k}": v for k, v in eval_metrics.items()},
                        step=episode,
                    )

                # Save best model
                if eval_reward > best_eval_reward:
                    best_eval_reward = eval_reward
                    agent.save(models_dir / "best")
                    logger.info("  ↑ New best eval reward: %.1f  (saved)", best_eval_reward)

                # Early stopping
                if early_stopper and early_stopper.step(eval_reward):
                    logger.info("Early stopping triggered at episode %d.", episode)
                    break

            # ── Checkpoint ────────────────────────────────────────────
            if episode % train_cfg.save_frequency == 0:
                ckpt_dir = models_dir / f"checkpoint_ep{episode:05d}"
                agent.save(ckpt_dir)
                if mlflow:
                    mlflow.log_artifact(str(ckpt_dir), artifact_path="checkpoints")

        # ------------------------------------------------------------------
        # 6. Final evaluation & artifacts
        # ------------------------------------------------------------------
        logger.info("Training complete. Running final evaluation …")
        final_eval = agent.evaluate(eval_env, n_episodes=20)
        logger.info(
            "Final eval  mean=%.1f  svc=%.2f",
            final_eval["eval_mean_reward"],
            final_eval["eval_mean_service_level"],
        )

        agent.save(models_dir / "final")
        tracker.to_csv()
        tracker.to_json()
        summary = {**tracker.summary(), **final_eval}
        tracker.save_summary()

        # Plots
        history    = tracker._records
        rewards    = [r["total_reward"] for r in history]
        svc_levels = [r.get("service_level", 0) for r in history]

        plot_training_rewards(rewards, save_path=results_dir / "training_rewards.png")
        plot_service_levels(svc_levels, save_path=results_dir / "service_levels.png")

        # ------------------------------------------------------------------
        # 7. Baseline comparison
        # ------------------------------------------------------------------
        logger.info("Running baseline policy comparison …")
        baselines    = build_baseline_policies(cfg, n_actions=env.action_space_size())
        baseline_results = {}
        for bp in baselines:
            br = bp.evaluate(eval_env, n_episodes=20)
            baseline_results[bp.name] = br
            logger.info(
                "  Baseline %-14s  mean_reward=%.1f  service=%.2f",
                bp.name, br["eval_mean_reward"], br["eval_mean_service_level"],
            )
            if mlflow:
                mlflow.log_metrics(
                    {f"baseline_{bp.name}_{k}": v
                     for k, v in br.items()
                     if isinstance(v, (int, float))},
                    step=train_cfg.n_episodes,
                )

        summary["baselines"] = baseline_results

        # ------------------------------------------------------------------
        # 8. MLflow — log final artifacts
        # ------------------------------------------------------------------
        if mlflow:
            mlflow.log_metrics(
                {k: v for k, v in final_eval.items() if isinstance(v, (int, float))},
                step=train_cfg.n_episodes,
            )
            mlflow.log_artifact(str(results_dir / "training_rewards.png"))
            mlflow.log_artifact(str(results_dir / "service_levels.png"))
            summary_file = results_dir / "training_summary.json"
            if summary_file.exists():
                mlflow.log_artifact(str(summary_file))
            # Register model
            model_path = str(models_dir / "final")
            mlflow.log_artifact(model_path, artifact_path="model")
            logger.info("Model artifact logged to MLflow.")

    finally:
        if mlflow and mlflow_run:
            mlflow.end_run()
            logger.info("MLflow run ended.")

    logger.info("All artifacts saved to: %s", results_dir)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train RL inventory agent (DQN or Q-learning)"
    )
    p.add_argument("--config",    default=None,       help="Path to YAML config")
    p.add_argument("--agent",     default=None,       help="Agent type: dqn | q_learning")
    p.add_argument("--episodes",  type=int,           help="Override n_episodes")
    p.add_argument("--seed",      type=int,           help="Random seed")
    p.add_argument("--lr",        type=float,         help="Learning rate")
    p.add_argument("--gamma",     type=float,         help="Discount factor γ")
    p.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    p.add_argument("--device",    default="cpu",      help="Torch device (cpu | cuda)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    overrides: dict = {}
    if args.agent:
        overrides.setdefault("agent", {})["type"] = args.agent
    if args.episodes:
        overrides.setdefault("training", {})["n_episodes"] = args.episodes
    if args.seed:
        overrides.setdefault("project", {})["seed"] = args.seed
    if args.lr:
        overrides.setdefault("agent", {}).setdefault("dqn", {})["learning_rate"] = args.lr
    if args.gamma:
        overrides.setdefault("agent", {})["discount_factor"] = args.gamma

    train(
        cfg_path=args.config,
        overrides=overrides or None,
        use_mlflow=not args.no_mlflow,
        device=args.device,
    )
