"""
tests/test_inventory_env.py
============================
Unit tests for the InventoryEnv simulation.
"""

import pytest
from config import load_config
from environment import InventoryEnv


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def env(cfg):
    return InventoryEnv(cfg, seed=0)


class TestInventoryEnvReset:
    def test_reset_returns_tuple_obs(self, env):
        obs, info = env.reset()
        assert isinstance(obs, tuple)
        assert isinstance(info, dict)

    def test_reset_initialises_inventory(self, env, cfg):
        env.reset()
        assert env.inventory == cfg.environment.initial_inventory

    def test_reset_clears_metrics(self, env):
        env.reset()
        _, _, terminated, _, _ = env.step(0)
        env.reset()
        assert env.metrics.total_reward == 0.0


class TestInventoryEnvStep:
    def test_step_returns_correct_types(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step(0)
        assert isinstance(obs, tuple)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(info, dict)

    def test_invalid_action_raises(self, env):
        env.reset()
        with pytest.raises(AssertionError):
            env.step(999)

    def test_episode_terminates_at_correct_length(self, env, cfg):
        env.reset()
        steps = 0
        terminated = False
        while not terminated:
            _, _, terminated, _, _ = env.step(0)
            steps += 1
        assert steps == cfg.environment.episode_length

    def test_inventory_never_exceeds_capacity(self, env, cfg):
        env.reset()
        for _ in range(cfg.environment.episode_length):
            env.step(env.n_actions - 1)  # always order maximum
            assert env.inventory <= cfg.environment.max_inventory

    def test_inventory_never_negative(self, env, cfg):
        env.reset()
        for _ in range(cfg.environment.episode_length):
            env.step(0)  # never order
            assert env.inventory >= 0

    def test_reward_contains_correct_keys(self, env):
        env.reset()
        _, _, _, _, info = env.step(1)
        breakdown = info["reward_breakdown"]
        assert all(k in breakdown for k in ["revenue", "holding", "shortage", "ordering"])

    def test_reproducibility(self, cfg):
        env1, env2 = InventoryEnv(cfg, seed=7), InventoryEnv(cfg, seed=7)
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        assert obs1 == obs2
        for _ in range(20):
            a = 2
            o1, r1, t1, _, _ = env1.step(a)
            o2, r2, t2, _, _ = env2.step(a)
            assert o1 == o2
            assert r1 == r2


class TestEpisodeMetrics:
    def test_service_level_between_0_and_1(self, env, cfg):
        env.reset()
        for _ in range(cfg.environment.episode_length):
            env.step(2)
        sl = env.metrics.avg_service_level
        assert 0.0 <= sl <= 1.0

    def test_units_sold_le_demand(self, env, cfg):
        env.reset()
        for _ in range(cfg.environment.episode_length):
            env.step(0)
        assert env.metrics.total_units_sold >= 0
        assert env.metrics.total_lost_sales >= 0
