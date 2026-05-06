"""
dashboard/app.py
=================
Streamlit dashboard for the RL Inventory Optimization project.

Features
--------
  • Live training: launch training runs from the UI with real-time reward chart
  • Policy comparison: bar/radar/cost charts from saved evaluation results
  • Sensitivity analysis: tornado chart + heatmap from sweep JSON
  • Inventory explorer: replay a saved episode trace interactively
  • MLflow panel: quick-link to MLflow UI

Run
---
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path

# Make sure project root is on sys.path when running from dashboard/
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="RL Inventory Optimization",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy imports ────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

_RESULTS_DIR = _ROOT / "results"
_MODELS_DIR  = _ROOT / "models"
_MLFLOW_URI  = "http://localhost:5001"


# ===========================================================================
# Helpers
# ===========================================================================

def _load_json(path: Path):
    if path.exists():
        with path.open() as fh:
            return json.load(fh)
    return None


def _load_csv(path: Path):
    try:
        import pandas as pd
        if path.exists():
            return pd.read_csv(path)
    except ImportError:
        pass
    return None


def _section(title: str, icon: str = ""):
    st.markdown(f"### {icon} {title}")
    st.markdown("---")


# ===========================================================================
# Sidebar
# ===========================================================================

def _sidebar():
    with st.sidebar:
        st.image("https://raw.githubusercontent.com/twitter/twemoji/master/assets/svg/1f4e6.svg",
                 width=60)
        st.title("RL Inventory\nOptimization")
        st.caption("Phase 3 — Evaluation Dashboard")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "📊 Overview",
                "🤖 Policy Comparison",
                "🧪 Sensitivity Analysis",
                "📈 Training History",
                "🗺 Episode Explorer",
                "🔬 MLflow Panel",
                "⚙️ Run Training",
            ],
            index=0,
        )
        st.markdown("---")
        st.caption(f"Results: `{_RESULTS_DIR}`")
        st.caption(f"Models:  `{_MODELS_DIR}`")

    return page


# ===========================================================================
# Pages
# ===========================================================================

def page_overview():
    st.title("📦 RL Inventory Optimization — Dashboard")
    st.markdown(
        """
        This dashboard visualises all outputs of the **RL Adaptive Inventory
        Optimization** project.  Navigate using the sidebar.

        | Section | Contents |
        |---------|----------|
        | **Policy Comparison** | RL vs Random / EOQ / Fixed-Order metrics |
        | **Sensitivity Analysis** | Tornado + heatmap across parameter sweeps |
        | **Training History** | Reward & service-level learning curves |
        | **Episode Explorer** | Interactive inventory / demand trace replay |
        | **MLflow Panel** | Quick-link to the experiment tracking UI |
        | **Run Training** | Launch RL training directly from the browser |
        """
    )

    # Quick-stat cards from RL evaluation
    rl_eval = _load_json(_RESULTS_DIR / "rl_evaluation.json")
    comp    = _load_json(_RESULTS_DIR / "baseline_comparison.json")

    if rl_eval:
        st.markdown("---")
        st.markdown("#### ✅ Latest RL Evaluation")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Reward",    f"{rl_eval.get('mean_reward', 0):,.0f}")
        c2.metric("Std Reward",     f"±{rl_eval.get('std_reward', 0):,.0f}")
        c3.metric("Service Level",  f"{rl_eval.get('mean_service_level', 0):.1%}")
        c4.metric("Mean Profit",    f"${rl_eval.get('mean_profit', 0):,.0f}")
    else:
        st.info("No evaluation results found.  Run `python run_evaluation.py --model models/best` first.")

    if comp:
        improvement = comp.get("improvement_pct", 0)
        best = comp.get("best_baseline", "N/A")
        color = "normal" if improvement >= 0 else "inverse"
        st.metric(
            label=f"Improvement over best baseline ({best})",
            value=f"{improvement:+.1f}%",
            delta=f"{improvement:+.1f}%",
            delta_color=color,
        )


def page_policy_comparison():
    _section("Policy Comparison", "🤖")

    comp = _load_json(_RESULTS_DIR / "baseline_comparison.json")
    if not comp:
        st.warning("No comparison data found.  Run `python run_evaluation.py --model models/best`.")
        return

    rows = comp.get("comparison_table", [])
    if not rows:
        st.warning("Comparison table is empty.")
        return

    import pandas as pd
    df = pd.DataFrame(rows)

    # ── Summary table ─────────────────────────────────────────────────
    st.markdown("#### 📋 Comparison Table")
    display_cols = [
        "rank", "policy", "eval_mean_reward", "eval_std_reward",
        "eval_mean_service_level", "mean_profit",
        "mean_holding_cost", "mean_shortage_cost", "mean_ordering_cost",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    fmt = {
        "eval_mean_reward": "{:,.1f}",
        "eval_std_reward": "{:,.1f}",
        "eval_mean_service_level": "{:.1%}",
        "mean_profit": "${:,.1f}",
        "mean_holding_cost": "${:,.1f}",
        "mean_shortage_cost": "${:,.1f}",
        "mean_ordering_cost": "${:,.1f}",
    }
    st.dataframe(
        df[display_cols].style.format(
            {k: v for k, v in fmt.items() if k in df.columns}
        ),
        use_container_width=True,
    )

    # ── Bar charts ────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        img_path = _RESULTS_DIR / "comparison_reward_bar.png"
        if img_path.exists():
            st.image(str(img_path), caption="Mean Reward by Policy", use_container_width=True)
        elif _HAS_MPL:
            from utils.viz_advanced import plot_comparison_bar
            fig = plot_comparison_bar(rows, metric="eval_mean_reward")
            if fig:
                st.pyplot(fig)

    with col2:
        img_path = _RESULTS_DIR / "comparison_service_bar.png"
        if img_path.exists():
            st.image(str(img_path), caption="Service Level by Policy", use_container_width=True)
        elif _HAS_MPL:
            from utils.viz_advanced import plot_comparison_bar
            fig = plot_comparison_bar(rows, metric="eval_mean_service_level")
            if fig:
                st.pyplot(fig)

    # ── Radar ─────────────────────────────────────────────────────────
    img_path = _RESULTS_DIR / "comparison_radar.png"
    if img_path.exists():
        st.image(str(img_path), caption="Multi-Metric Radar", use_container_width=True)

    # ── Cost breakdown ────────────────────────────────────────────────
    img_path = _RESULTS_DIR / "comparison_cost_breakdown.png"
    if img_path.exists():
        st.image(str(img_path), caption="Cost & Revenue Breakdown", use_container_width=True)


def page_sensitivity():
    _section("Sensitivity Analysis", "🧪")

    sens = _load_json(_RESULTS_DIR / "sensitivity_results.json")
    if not sens:
        st.warning(
            "No sensitivity data found.  Run:\n"
            "`python sensitivity_analysis.py --episodes 150`"
        )
        return

    scores = sens.get("sensitivity_scores", {})
    top = sens.get("top_sensitive_params", [])

    st.markdown(f"**Parameters swept:** {len(scores)}  |  "
                f"**Episodes per trial:** {sens.get('n_episodes_per_trial')}  |  "
                f"**Total time:** {sens.get('total_elapsed_sec', 0):.0f}s")

    # Top ranking
    if scores:
        import pandas as pd
        score_df = pd.DataFrame(
            [{"Parameter": k, "Reward Range": round(v, 1)} for k, v in scores.items()]
        ).sort_values("Reward Range", ascending=False)
        st.markdown("#### Sensitivity Ranking")
        st.dataframe(score_df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        img = _RESULTS_DIR / "sensitivity_tornado.png"
        if img.exists():
            st.image(str(img), caption="Tornado Chart", use_container_width=True)

    with col2:
        img = _RESULTS_DIR / "sensitivity_heatmap.png"
        if img.exists():
            st.image(str(img), caption="Sensitivity Heatmap", use_container_width=True)

    # ── Per-parameter curves ──────────────────────────────────────────
    st.markdown("#### Per-Parameter Sweep Curves")
    param_results = sens.get("results", {})
    if param_results and _HAS_MPL:
        selected = st.selectbox("Select parameter", list(param_results.keys()))
        if selected:
            res = param_results[selected]
            sweep = res.get("sweep", [])
            if sweep:
                x = [s["param_value"] for s in sweep]
                y = [s.get("mean_reward", 0) for s in sweep]
                svc = [s.get("mean_service_level", 0) for s in sweep]

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
                ax1.plot(x, y, marker="o", color="#2196F3")
                ax1.set_xlabel(res.get("label", selected))
                ax1.set_ylabel("Mean Reward")
                ax1.set_title("Reward vs Parameter")
                ax1.grid(True, alpha=0.3)

                ax2.plot(x, svc, marker="s", color="#4CAF50")
                ax2.set_xlabel(res.get("label", selected))
                ax2.set_ylabel("Service Level")
                ax2.set_title("Service Level vs Parameter")
                ax2.grid(True, alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig)


def page_training_history():
    _section("Training History", "📈")

    # Try images first
    for img_name, caption in [
        ("training_rewards.png", "Training Rewards"),
        ("service_levels.png", "Service Levels"),
    ]:
        img_path = _RESULTS_DIR / img_name
        if img_path.exists():
            st.image(str(img_path), caption=caption, use_container_width=True)

    # CSV history
    csv_path = _RESULTS_DIR / "training_history.csv"
    df = _load_csv(csv_path)
    if df is not None and not df.empty:
        st.markdown("#### Raw Training History (last 20 rows)")
        st.dataframe(df.tail(20), use_container_width=True)

        if "total_reward" in df.columns and _HAS_MPL:
            window = st.slider("Smoothing window", 10, 200, 50)
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(df["total_reward"].values, alpha=0.3, color="#4C72B0",
                    linewidth=0.7, label="Episode reward")
            rolling = df["total_reward"].rolling(window).mean()
            ax.plot(rolling.values, color="#C44E52", linewidth=2,
                    label=f"Rolling mean (w={window})")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Total Reward")
            ax.set_title("Training Reward Curve")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)
    else:
        st.info("No training_history.csv found.  Train the agent first.")


def page_episode_explorer():
    _section("Episode Explorer", "🗺")
    st.markdown("Replay the inventory / demand trace from a saved evaluation episode.")

    rl_eval = _load_json(_RESULTS_DIR / "rl_evaluation.json")
    # Traces are stripped from compact JSON — check full report
    full = _load_json(_RESULTS_DIR / "full_evaluation_report.json")
    trace_inv = trace_dem = trace_ord = None

    if full:
        rl_section = full.get("rl_evaluation", {})
        trace_inv = rl_section.get("trace_inventory")
        trace_dem = rl_section.get("trace_demand")
        trace_ord = rl_section.get("trace_orders")

    # Try dedicated trace image
    img_path = _RESULTS_DIR / "rl_episode_trace.png"
    if img_path.exists():
        st.image(str(img_path), caption="RL Episode Trace (Inventory vs Demand)",
                 use_container_width=True)

    if trace_inv and _HAS_MPL:
        n_steps = len(trace_inv)
        t_range = st.slider("Time range (days)", 0, n_steps, (0, min(90, n_steps)))
        t0, t1 = t_range

        inv = trace_inv[t0:t1]
        dem = trace_dem[t0:t1] if trace_dem else []
        ord_ = trace_ord[t0:t1] if trace_ord else []
        t = np.arange(t0, t1)

        fig, ax1 = plt.subplots(figsize=(12, 4))
        ax1.fill_between(t, inv, alpha=0.25, color="#4C72B0")
        ax1.plot(t, inv, color="#4C72B0", linewidth=1.4, label="Inventory")
        ax1.set_ylabel("Inventory (units)", color="#4C72B0")

        if dem:
            ax2 = ax1.twinx()
            ax2.plot(t, dem, color="#C44E52", linewidth=1.2, alpha=0.8, label="Demand")
            ax2.set_ylabel("Demand (units)", color="#C44E52")

        if ord_:
            ord_arr = np.array(ord_)
            placed = np.where(ord_arr > 0)[0]
            ax1.vlines(t[placed] if len(placed) else [], 0,
                       ord_arr[placed] if len(placed) else [],
                       color="#55A868", alpha=0.5, label="Order")

        ax1.set_xlabel("Time Step (day)")
        ax1.set_title("Inventory vs Demand — Episode Trace")
        ax1.grid(True, alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)

        # Summary stats
        col1, col2, col3 = st.columns(3)
        col1.metric("Avg Inventory", f"{np.mean(inv):.1f}")
        if dem:
            col2.metric("Avg Demand", f"{np.mean(dem):.1f}")
        if ord_:
            col3.metric("Total Ordered", f"{sum(ord_)}")
    else:
        st.info("No episode trace available.  Run `python run_evaluation.py --model models/best` to generate.")


def page_mlflow():
    _section("MLflow Panel", "🔬")
    st.markdown(
        f"""
        MLflow is the experiment tracker for this project.

        **Tracking URI:** `{_MLFLOW_URI}`

        #### Launch MLflow UI
        ```bash
        mlflow ui --host 0.0.0.0 --port 5001 --backend-store-uri mlruns/
        ```
        Then open [http://localhost:5001]({_MLFLOW_URI}) in your browser.

        #### What's tracked
        - Per-episode rewards, service levels, epsilon
        - Evaluation metrics (every `eval_frequency` episodes)
        - Hyperparameters (lr, gamma, batch_size, …)
        - Model artifacts (best + checkpoints + final)
        - Baseline comparison metrics
        """
    )

    mlruns = _ROOT / "mlruns"
    if mlruns.exists():
        experiments = [d for d in mlruns.iterdir() if d.is_dir()]
        st.success(f"✅ MLflow artefacts found ({len(experiments)} experiment directories)")
        with st.expander("Show experiment directories"):
            for d in experiments:
                st.code(str(d))
    else:
        st.warning("No `mlruns/` directory found.  Run training with MLflow enabled.")

    # Show latest run summary if available
    summary = _load_json(_RESULTS_DIR / "training_summary.json")
    if summary:
        st.markdown("#### Latest Training Summary")
        st.json(summary)


def page_run_training():
    _section("Run Training", "⚙️")
    st.markdown("Launch a training run from the browser.  Requires the virtual environment to be active.")

    col1, col2 = st.columns(2)
    with col1:
        agent_type = st.selectbox("Agent type", ["dqn", "q_learning"])
        n_episodes = st.number_input("Episodes", min_value=50, max_value=5000, value=300, step=50)
        seed = st.number_input("Seed", value=42)
        use_mlflow = st.checkbox("Enable MLflow", value=False,
                                 help="MLflow server must be running on port 5001")

    with col2:
        lr = st.number_input("Learning rate (DQN)", value=0.0005, format="%.5f", step=0.0001)
        gamma = st.number_input("Discount factor γ", value=0.99, format="%.4f", step=0.001,
                                min_value=0.80, max_value=0.9999)
        eval_freq = st.number_input("Eval frequency", value=50, step=10)

    st.markdown("#### Generated Command")
    mlflow_flag = "" if use_mlflow else " --no-mlflow"
    cmd = (
        f"python train.py --agent {agent_type}"
        f" --episodes {n_episodes}"
        f" --seed {seed}"
        f" --lr {lr}"
        f" --gamma {gamma}"
        f"{mlflow_flag}"
    )
    st.code(cmd, language="bash")

    if st.button("📋 Copy command to clipboard"):
        st.write("*(Copy the command above manually — browser clipboard access requires HTTPS)*")

    st.info(
        "To run training directly, paste the command above into your terminal "
        "(with the virtual environment activated)."
    )

    # Show existing models
    if _MODELS_DIR.exists():
        model_dirs = [d for d in _MODELS_DIR.iterdir() if d.is_dir()]
        if model_dirs:
            st.markdown("#### Existing Saved Models")
            for d in sorted(model_dirs):
                st.code(str(d))
        else:
            st.info("No saved models found yet.")


# ===========================================================================
# Main
# ===========================================================================

def main():
    page = _sidebar()

    if page.startswith("📊"):
        page_overview()
    elif page.startswith("🤖"):
        page_policy_comparison()
    elif page.startswith("🧪"):
        page_sensitivity()
    elif page.startswith("📈"):
        page_training_history()
    elif page.startswith("🗺"):
        page_episode_explorer()
    elif page.startswith("🔬"):
        page_mlflow()
    elif page.startswith("⚙️"):
        page_run_training()


if __name__ == "__main__":
    main()
