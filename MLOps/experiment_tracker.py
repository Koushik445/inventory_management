"""
MLOps/experiment_tracker.py
============================
Thin wrapper around the MLflow Python client for the RL inventory project.

Responsibilities
----------------
  - Create / reuse MLflow experiments
  - Log hyperparameters, per-episode metrics, and evaluation results
  - Register the final model in the MLflow Model Registry
  - Provide a one-call context manager for a full training run

Usage
-----
    from MLOps.experiment_tracker import ExperimentTracker

    tracker = ExperimentTracker(cfg)
    with tracker.start_run(run_name="dqn_baseline") as run:
        tracker.log_params({"lr": 0.001, "batch_size": 64})
        for ep in range(n_episodes):
            ...
            tracker.log_episode(ep, total_reward, epsilon, service_level)
        tracker.log_eval(final_eval_metrics)
        tracker.register_model(model_path="models/final", stage="Staging")
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any, Generator

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """
    MLflow-backed experiment tracker.

    Parameters
    ----------
    cfg : ConfigNamespace — master config (uses cfg.mlflow section)
    """

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._mlflow = None
        self._active_run = None
        self._enabled: bool = cfg.mlflow.enabled

        if self._enabled:
            self._mlflow = self._init_mlflow()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _init_mlflow(self):
        try:
            import mlflow
            mlflow.set_tracking_uri(self.cfg.mlflow.tracking_uri)
            mlflow.set_experiment(self.cfg.mlflow.experiment_name)
            logger.info(
                "MLflow connected | uri=%s  experiment=%s",
                self.cfg.mlflow.tracking_uri,
                self.cfg.mlflow.experiment_name,
            )
            return mlflow
        except Exception as exc:
            logger.warning("MLflow init failed (%s) — tracking disabled.", exc)
            self._enabled = False
            return None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def start_run(
        self,
        run_name: str | None = None,
        tags: dict | None = None,
    ) -> Generator[Any, None, None]:
        """
        Context manager that starts and ends an MLflow run.

        Usage::

            with tracker.start_run("my_run") as run:
                tracker.log_params(...)
        """
        if not self._enabled:
            yield None
            return

        run_tags = dict(self.cfg.mlflow.run_tags)
        if tags:
            run_tags.update(tags)

        with self._mlflow.start_run(run_name=run_name, tags=run_tags) as run:
            self._active_run = run
            logger.info("MLflow run started | id=%s", run.info.run_id)
            try:
                yield run
            finally:
                self._active_run = None
                logger.info("MLflow run ended.")

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def log_params(self, params: dict) -> None:
        """Log a flat dict of hyperparameters."""
        if not self._enabled:
            return
        self._mlflow.log_params(params)

    def log_episode(
        self,
        episode: int,
        total_reward: float,
        epsilon: float,
        service_level: float,
        extra: dict | None = None,
    ) -> None:
        """Log per-episode scalar metrics."""
        if not self._enabled:
            return
        metrics = {
            "train_reward":  total_reward,
            "epsilon":       epsilon,
            "service_level": service_level,
        }
        if extra:
            metrics.update(extra)
        self._mlflow.log_metrics(metrics, step=episode)

    def log_eval(self, eval_metrics: dict, step: int | None = None) -> None:
        """Log evaluation metrics dict."""
        if not self._enabled:
            return
        numeric = {k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))}
        self._mlflow.log_metrics(numeric, step=step)

    def log_baseline(self, policy_name: str, metrics: dict, step: int = 0) -> None:
        """Log baseline policy metrics with a policy-prefixed key."""
        if not self._enabled:
            return
        prefixed = {
            f"baseline_{policy_name}_{k}": v
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        self._mlflow.log_metrics(prefixed, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        """Upload a file or directory to the MLflow artifact store."""
        if not self._enabled:
            return
        path = str(path)
        if artifact_path:
            self._mlflow.log_artifact(path, artifact_path=artifact_path)
        else:
            self._mlflow.log_artifact(path)

    def log_artifacts_dir(self, directory: str | Path, artifact_path: str | None = None) -> None:
        """Upload all files in a directory."""
        if not self._enabled:
            return
        self._mlflow.log_artifacts(str(directory), artifact_path=artifact_path)

    # ------------------------------------------------------------------
    # Model Registry
    # ------------------------------------------------------------------

    def register_model(
        self,
        model_path: str | Path,
        model_name: str | None = None,
        stage: str = "Staging",
    ) -> None:
        """
        Log model artifact and register it in the MLflow Model Registry.

        Parameters
        ----------
        model_path : path to the saved model directory (e.g. "models/final")
        model_name : registry name (defaults to cfg.mlflow.register_model_name)
        stage      : "Staging" | "Production" | "Archived"
        """
        if not self._enabled:
            return

        name = model_name or self.cfg.mlflow.register_model_name

        try:
            # Log as generic artifact
            self._mlflow.log_artifact(str(model_path), artifact_path="model")

            # Register with the Model Registry
            run_id = self._active_run.info.run_id if self._active_run else None
            if run_id:
                model_uri = f"runs:/{run_id}/model"
                mv = self._mlflow.register_model(model_uri=model_uri, name=name)
                logger.info(
                    "Model registered | name=%s  version=%s  stage=%s",
                    name, mv.version, stage,
                )
                # Transition to requested stage
                client = self._mlflow.tracking.MlflowClient()
                client.transition_model_version_stage(
                    name=name,
                    version=mv.version,
                    stage=stage,
                )
        except Exception as exc:
            logger.warning("Model registration failed: %s", exc)

    # ------------------------------------------------------------------
    # Run info
    # ------------------------------------------------------------------

    @property
    def run_id(self) -> str | None:
        if self._active_run:
            return self._active_run.info.run_id
        return None

    @property
    def enabled(self) -> bool:
        return self._enabled
