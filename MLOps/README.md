# MLOps/ — Experiment Tracking, Dockerization & Hyperparameter Tuning

This folder contains **all MLOps infrastructure** for Phase 2.  
It is deliberately self-contained so you can demo it independently from the RL code.

---

## Folder Structure

```
MLOps/
├── Dockerfile                # Training container image
├── docker-compose.yml        # Orchestrates trainer + MLflow server
├── experiment_tracker.py     # Thin MLflow wrapper used by train.py
├── artifact_registry.py      # Model registry CLI (promote, compare, export)
├── hparam_tuning.py          # Grid-search hyperparameter sweep
├── requirements-mlops.txt    # Server-side dependencies
└── README.md                 # This file
```

---

## 1 · MLflow Tracking Server

### Local (no Docker)

```bash
pip install mlflow
mlflow server \
    --host 0.0.0.0 \
    --port 5001 \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlflow-artifacts
```

Open **http://localhost:5001** in your browser.

---

## 2 · Docker — Full Stack

```bash
# From project root (one level above MLOps/)
cd rl_inventory

# Build & start MLflow server + training container
docker compose -f MLOps/docker-compose.yml up --build

# Start only the MLflow UI (no training)
docker compose -f MLOps/docker-compose.yml up mlflow-server

# Run a single training job manually
docker compose -f MLOps/docker-compose.yml run rl-trainer \
    python train.py --agent dqn --episodes 500
```

Ports:
| Service        | Port  |
|----------------|-------|
| MLflow UI      | 5001  |

Volumes (auto-created, data persists across runs):
| Volume            | Mounted at                |
|-------------------|---------------------------|
| `mlflow-artifacts`| MLflow artifact store     |
| `mlflow-db`       | SQLite backend            |
| `../results`      | Plots & CSVs from trainer |
| `../models`       | Model checkpoints         |

---

## 3 · Training with MLflow

```bash
# DQN + MLflow (default)
python train.py

# Q-learning + MLflow
python train.py --agent q_learning

# Disable MLflow (local-only run)
python train.py --no-mlflow

# Override hyperparams on CLI
python train.py --lr 0.001 --gamma 0.95 --episodes 800
```

Every run logs:
- **Parameters**: agent type, LR, batch size, hidden dims, ε schedule, …
- **Metrics** (per episode): `train_reward`, `epsilon`, `service_level`
- **Metrics** (eval): `eval_mean_reward`, `eval_std_reward`, `eval_mean_service_level`
- **Baseline metrics**: `baseline_random_*`, `baseline_eoq_*`, `baseline_fixed_order_*`
- **Artifacts**: training plots, metrics CSV, model checkpoints

---

## 4 · Hyperparameter Tuning

```bash
# Full DQN grid search (all combinations logged to MLflow)
python MLOps/hparam_tuning.py --agent dqn

# Quick smoke test (3 episodes per combo)
python MLOps/hparam_tuning.py --agent dqn --fast

# Q-learning sweep
python MLOps/hparam_tuning.py --agent q_learning --fast

# Save ranked results to custom CSV
python MLOps/hparam_tuning.py --output results/sweep_results.csv
```

The DQN grid searches over:
- Learning rate: `[0.0001, 0.0005, 0.001]`
- Discount factor: `[0.95, 0.99]`
- Batch size: `[32, 64]`
- ε decay: `[0.995, 0.997]`

→ 24 total combinations, each logged as a separate MLflow run.

---

## 5 · Model Registry

```bash
# List all registered models
python MLOps/artifact_registry.py --list

# Rank runs by eval_mean_reward (top 5)
python MLOps/artifact_registry.py --compare --metric eval_mean_reward --top 5

# Promote model version 3 to Production
python MLOps/artifact_registry.py --promote InventoryDQN --version 3 --stage Production

# Export a run's params + metrics to JSON
python MLOps/artifact_registry.py --export <run_id> --output results/run_summary.json
```

---

## 6 · Experiment Tracker (for developers)

`experiment_tracker.py` is imported by `train.py`.  
You can also use it directly in notebooks or custom scripts:

```python
from config import load_config
from MLOps.experiment_tracker import ExperimentTracker

cfg = load_config()
tracker = ExperimentTracker(cfg)

with tracker.start_run(run_name="my_experiment") as run:
    tracker.log_params({"lr": 0.001, "batch_size": 64})
    for ep in range(100):
        tracker.log_episode(ep, total_reward=42.0, epsilon=0.5, service_level=0.93)
    tracker.log_eval({"eval_mean_reward": 150.0})
    tracker.register_model("models/final", stage="Staging")
```

---

## Quick-Start Checklist

- [ ] `pip install -r requirements.txt` (project root)
- [ ] `pip install -r MLOps/requirements-mlops.txt`
- [ ] Start MLflow server (local **or** Docker)
- [ ] `python train.py` — check http://localhost:5001 for live metrics
- [ ] `python MLOps/hparam_tuning.py --fast` — run a quick sweep
- [ ] `python MLOps/artifact_registry.py --compare` — find best run
- [ ] `python MLOps/artifact_registry.py --promote InventoryDQN --version 1 --stage Production`
