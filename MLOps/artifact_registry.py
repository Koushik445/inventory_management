"""
MLOps/artifact_registry.py
===========================
Utilities for interacting with the MLflow Model Registry.

Provides:
  - list_registered_models()      — show all registered model versions
  - promote_model()               — move a version to a new stage
  - load_best_model_path()        — return local path for the best Production model
  - compare_runs()                — rank MLflow runs by a target metric
  - export_run_summary()          — dump a run's params + metrics to JSON

Usage
-----
    python MLOps/artifact_registry.py --list
    python MLOps/artifact_registry.py --promote InventoryDQN --version 3 --stage Production
    python MLOps/artifact_registry.py --compare --metric eval_mean_reward --top 5
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def _get_client(tracking_uri: str = "http://localhost:5001"):
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        return mlflow.tracking.MlflowClient()
    except ImportError:
        logger.error("MLflow not installed. Run: pip install mlflow")
        sys.exit(1)


# ---------------------------------------------------------------------------
# List registered models
# ---------------------------------------------------------------------------

def list_registered_models(tracking_uri: str = "http://localhost:5001") -> None:
    """Print all registered models and their versions."""
    client = _get_client(tracking_uri)
    models = client.search_registered_models()

    if not models:
        print("No registered models found.")
        return

    print(f"\n{'Model Name':<30} {'Version':<10} {'Stage':<15} {'Run ID'}")
    print("-" * 75)
    for rm in models:
        for mv in client.get_latest_versions(rm.name):
            print(
                f"{rm.name:<30} {mv.version:<10} {mv.current_stage:<15} {mv.run_id}"
            )


# ---------------------------------------------------------------------------
# Promote model
# ---------------------------------------------------------------------------

def promote_model(
    model_name: str,
    version: int,
    stage: str = "Production",
    tracking_uri: str = "http://localhost:5001",
) -> None:
    """
    Transition a model version to a new stage.

    Parameters
    ----------
    model_name : str   — registered model name (e.g. "InventoryDQN")
    version    : int   — version number to promote
    stage      : str   — "Staging" | "Production" | "Archived"
    """
    client = _get_client(tracking_uri)
    client.transition_model_version_stage(
        name=model_name,
        version=str(version),
        stage=stage,
        archive_existing_versions=(stage == "Production"),
    )
    logger.info("✓ %s v%s → %s", model_name, version, stage)


# ---------------------------------------------------------------------------
# Compare runs
# ---------------------------------------------------------------------------

def compare_runs(
    experiment_name: str = "rl_inventory_optimization",
    metric: str = "eval_mean_reward",
    top_n: int = 5,
    tracking_uri: str = "http://localhost:5001",
) -> list[dict]:
    """
    Return the top-N runs sorted by *metric* (descending).

    Parameters
    ----------
    experiment_name : str
    metric          : str — MLflow metric key to rank by
    top_n           : int — number of runs to return

    Returns
    -------
    list[dict] — run summaries with params and the target metric
    """
    try:
        import mlflow
    except ImportError:
        logger.error("MLflow not installed.")
        return []

    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.{metric} DESC"],
        max_results=top_n,
    )

    if runs.empty:
        print(f"No runs found in experiment '{experiment_name}'.")
        return []

    metric_col = f"metrics.{metric}"
    print(f"\nTop {top_n} runs ranked by '{metric}':")
    print(f"{'Rank':<6} {'Run ID':<14} {metric:<22} {'Agent':<12} {'Notes'}")
    print("-" * 75)

    results = []
    for rank, (_, row) in enumerate(runs.iterrows(), 1):
        run_id     = row.get("run_id", "?")[:12]
        val        = row.get(metric_col, float("nan"))
        agent_type = row.get("params.agent_type", "?")
        print(f"{rank:<6} {run_id:<14} {val:<22.4f} {agent_type}")
        results.append({"rank": rank, "run_id": row.get("run_id"), metric: val})

    return results


# ---------------------------------------------------------------------------
# Export run summary
# ---------------------------------------------------------------------------

def export_run_summary(
    run_id: str,
    output_path: str | None = None,
    tracking_uri: str = "http://localhost:5001",
) -> dict:
    """
    Export a run's parameters and metrics to a JSON file.

    Parameters
    ----------
    run_id      : str
    output_path : str | None — if None, prints to stdout

    Returns
    -------
    dict — {"params": {...}, "metrics": {...}, "tags": {...}}
    """
    client = _get_client(tracking_uri)
    run    = client.get_run(run_id)

    summary = {
        "run_id":  run_id,
        "status":  run.info.status,
        "params":  dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "tags":    dict(run.data.tags),
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Run summary saved → %s", output_path)
    else:
        print(json.dumps(summary, indent=2))

    return summary


# ---------------------------------------------------------------------------
# Load best model path
# ---------------------------------------------------------------------------

def load_best_model_path(
    model_name: str = "InventoryDQN",
    stage: str = "Production",
    tracking_uri: str = "http://localhost:5001",
) -> str | None:
    """
    Return the local download path for the latest Production model artifact.

    Parameters
    ----------
    model_name : str
    stage      : str — model stage to retrieve from
    """
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(model_name, stages=[stage])
        if not versions:
            logger.warning("No %s versions in stage '%s'.", model_name, stage)
            return None
        mv  = versions[0]
        uri = f"models:/{model_name}/{stage}"
        local_path = mlflow.artifacts.download_artifacts(uri)
        logger.info("Model downloaded from registry → %s", local_path)
        return local_path
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLflow artifact registry utilities")
    p.add_argument("--uri",     default="http://localhost:5001", help="MLflow tracking URI")
    p.add_argument("--list",    action="store_true", help="List all registered models")
    p.add_argument("--promote", metavar="MODEL",     help="Model name to promote")
    p.add_argument("--version", type=int,            help="Version number to promote")
    p.add_argument("--stage",   default="Production", help="Target stage")
    p.add_argument("--compare", action="store_true", help="Compare runs by metric")
    p.add_argument("--metric",  default="eval_mean_reward", help="Metric to rank by")
    p.add_argument("--top",     type=int, default=5, help="Number of top runs to show")
    p.add_argument("--export",  metavar="RUN_ID",    help="Export run summary")
    p.add_argument("--output",  default=None,        help="JSON output path for --export")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.list:
        list_registered_models(args.uri)

    elif args.promote:
        if not args.version:
            print("--version required with --promote")
            sys.exit(1)
        promote_model(args.promote, args.version, args.stage, args.uri)

    elif args.compare:
        compare_runs(metric=args.metric, top_n=args.top, tracking_uri=args.uri)

    elif args.export:
        export_run_summary(args.export, args.output, args.uri)

    else:
        print("No action specified. Use --list, --promote, --compare, or --export.")
        print("Run with --help for usage details.")
