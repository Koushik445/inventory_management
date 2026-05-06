"""
tests/test_q_learning_agent.py
================================
Unit tests for QTable and QLearningAgent.
"""

import numpy as np
import pytest

from config import load_config
from agent import QLearningAgent
from agent.q_table import QTable
from environment import InventoryEnv


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def agent(cfg):
    env = InventoryEnv(cfg, seed=0)
    return QLearningAgent(
        n_actions=env.action_space_size(),
        agent_cfg=cfg.agent,
        seed=0,
    )


# ---------------------------------------------------------------------------
# QTable tests
# ---------------------------------------------------------------------------

class TestQTable:
    def test_zero_init(self):
        qt = QTable(n_actions=4, init_strategy="zero")
        vals = qt[(0, 1, 2)]
        assert (vals == 0).all()

    def test_optimistic_init(self):
        qt = QTable(n_actions=4, init_strategy="optimistic", optimistic_value=5.0)
        vals = qt[(0,)]
        assert (vals == 5.0).all()

    def test_update_changes_value(self):
        qt = QTable(n_actions=4, init_strategy="zero")
        state = (0, 0, 0)
        qt.update(state=state, action=1, target=10.0, alpha=0.5)
        assert qt[state][1] == pytest.approx(5.0)

    def test_greedy_action_returns_valid_index(self):
        rng = np.random.default_rng(0)
        qt = QTable(n_actions=6, init_strategy="zero")
        state = (1, 2, 3)
        action = qt.greedy_action(state, rng)
        assert 0 <= action < 6

    def test_save_and_load(self, tmp_path):
        qt = QTable(n_actions=4, init_strategy="zero")
        state = (0, 1, 2)
        qt.update(state, 0, 10.0, 0.5)
        qt.save(tmp_path / "q_table.pkl")

        qt2 = QTable.load(tmp_path / "q_table.pkl")
        assert qt2[state][0] == pytest.approx(qt[state][0])

    def test_visit_counts_increment(self):
        qt = QTable(n_actions=3, init_strategy="zero")
        state = (0,)
        for _ in range(5):
            qt.update(state, 0, 1.0, 0.1)
        assert qt.visit_count(state, 0) == 5


# ---------------------------------------------------------------------------
# QLearningAgent tests
# ---------------------------------------------------------------------------

class TestQLearningAgent:
    def test_select_action_in_range(self, agent, cfg):
        env = InventoryEnv(cfg, seed=0)
        state, _ = env.reset()
        action = agent.select_action(state, training=True)
        assert 0 <= action < env.action_space_size()

    def test_update_increases_visit_count(self, agent, cfg):
        env = InventoryEnv(cfg, seed=0)
        state, _ = env.reset()
        action = agent.select_action(state, training=True)
        next_state, reward, terminated, _, _ = env.step(action)
        agent.update(state, action, reward, next_state, terminated)
        assert agent.q_table.visit_count(state, action) == 1

    def test_end_episode_returns_record(self, agent, cfg):
        env = InventoryEnv(cfg, seed=0)
        state, _ = env.reset()
        for _ in range(10):
            a = agent.select_action(state, training=True)
            ns, r, done, _, _ = env.step(a)
            agent.update(state, a, r, ns, done)
            state = ns
        record = agent.end_episode()
        assert record.n_steps == 10
        assert isinstance(record.avg_td_error, float)

    def test_epsilon_decays_over_episodes(self, agent, cfg):
        env = InventoryEnv(cfg, seed=0)
        initial_eps = agent.exploration.info.get("epsilon", None)
        if initial_eps is None:
            pytest.skip("Non-epsilon exploration strategy")

        for _ in range(20):
            state, _ = env.reset()
            done = False
            while not done:
                a = agent.select_action(state, training=True)
                ns, r, done, _, _ = env.step(a)
                agent.update(state, a, r, ns, done)
                state = ns
            agent.end_episode()

        final_eps = agent.exploration.info.get("epsilon")
        assert final_eps < initial_eps

    def test_eval_mode_selects_greedy_action(self, agent, cfg):
        """In eval mode the agent always picks a max-Q action (no random exploration)."""
        env = InventoryEnv(cfg, seed=42)
        state, _ = env.reset()

        # First teach the agent a clear preference for action 2
        for _ in range(50):
            agent.q_table.update(state, 2, target=100.0, alpha=1.0)

        # In eval mode the chosen action must always be the greedy one
        greedy_q = agent.q_table[state].max()
        for _ in range(20):
            action = agent.select_action(state, training=False)
            assert agent.q_table[state][action] == greedy_q

    def test_save_and_load(self, agent, cfg, tmp_path):
        env = InventoryEnv(cfg, seed=0)
        state, _ = env.reset()
        for _ in range(30):
            a = agent.select_action(state, training=True)
            ns, r, done, _, _ = env.step(a)
            agent.update(state, a, r, ns, done)
            state = ns

        agent.save(tmp_path)
        n_states_before = len(agent.q_table)

        agent2 = QLearningAgent(
            n_actions=env.action_space_size(),
            agent_cfg=cfg.agent,
            seed=0,
        )
        agent2.load(tmp_path)
        assert len(agent2.q_table) == n_states_before
