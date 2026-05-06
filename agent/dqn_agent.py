"""
agent/dqn_agent.py
===================
Deep Q-Network (DQN) agent for the inventory optimisation environment.

Implements:
  - Neural network Q-function (configurable hidden layers)
  - Experience replay buffer
  - Target network with periodic hard updates
  - Epsilon-greedy exploration via EpsilonScheduler
  - Optional gradient clipping

Algorithm
---------
DQN (Mnih et al., 2015):
  1. Store transition (s, a, r, s', done) in replay buffer
  2. Sample random mini-batch from buffer
  3. Compute target: y = r + γ · max_{a'} Q_target(s', a')  [if not terminal]
  4. Minimise loss: L = E[(y - Q(s, a; θ))²]
  5. Periodically copy θ → θ_target

References
----------
  Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from .epsilon_scheduler import EpsilonScheduler
from .replay_buffer import ReplayBuffer, Transition

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Q-Network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """
    Feedforward Q-network mapping state → Q(s, a) for all actions.

    Parameters
    ----------
    state_dim   : int  — dimension of the (continuous) state vector
    n_actions   : int  — number of discrete actions
    hidden_dims : list — sizes of hidden layers
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]

        layers: list[nn.Module] = []
        in_dim = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))

        self.net = nn.Sequential(*layers)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.net(x)


# ---------------------------------------------------------------------------
# Episode record
# ---------------------------------------------------------------------------

@dataclass
class DQNEpisodeRecord:
    """Summary of one training episode."""
    episode: int
    total_reward: float
    avg_loss: float
    n_steps: int
    epsilon: float
    service_level: float = 0.0

    def to_dict(self) -> dict:
        return {
            "episode": self.episode,
            "total_reward": round(self.total_reward, 4),
            "avg_loss": round(self.avg_loss, 6),
            "n_steps": self.n_steps,
            "explore_epsilon": round(self.epsilon, 4),
            "service_level": round(self.service_level, 4),
        }


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Deep Q-Network agent.

    Parameters
    ----------
    state_dim  : int          — dimension of the flat state vector
    n_actions  : int          — number of discrete actions
    agent_cfg  : ConfigNamespace — ``agent`` section of master config
    device     : str          — 'cpu' or 'cuda'
    seed       : int
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        agent_cfg,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma: float = agent_cfg.discount_factor
        self.batch_size: int = agent_cfg.dqn.batch_size
        self.target_update_freq: int = agent_cfg.dqn.target_update_freq
        self.grad_clip: float = agent_cfg.dqn.get("grad_clip", 10.0)

        self.device = torch.device(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        hidden_dims = list(agent_cfg.dqn.hidden_dims)

        # Online & target networks
        self.online_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self._sync_target()
        self.target_net.eval()

        # Optimiser
        lr = agent_cfg.dqn.learning_rate
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # Replay buffer
        buf_cfg = agent_cfg.dqn.replay_buffer
        self.replay_buffer = ReplayBuffer(
            capacity=buf_cfg.capacity,
            seed=seed,
        )
        self.min_buffer_size: int = buf_cfg.min_size_to_train

        # Epsilon scheduler
        self.epsilon_scheduler = EpsilonScheduler(agent_cfg.exploration)

        # Counters
        self.total_steps: int = 0
        self.total_episodes: int = 0
        self._episode_losses: list[float] = []

        logger.info(
            "DQNAgent | state_dim=%d n_actions=%d hidden=%s lr=%.4f γ=%.3f "
            "buf_cap=%d target_update=%d device=%s",
            state_dim, n_actions, hidden_dims, lr, self.gamma,
            buf_cfg.capacity, self.target_update_freq, device,
        )

    # ------------------------------------------------------------------
    # Core RL interface
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        ε-greedy action selection.

        Parameters
        ----------
        state    : np.ndarray — raw continuous state vector
        training : bool       — if False act greedily (evaluation)

        Returns
        -------
        int — action index
        """
        epsilon = self.epsilon_scheduler.epsilon if training else 0.0

        if training and random.random() < epsilon:
            return random.randint(0, self.n_actions - 1)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vals = self.online_net(state_t)
        return int(q_vals.argmax(dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Push a transition into the replay buffer."""
        self.replay_buffer.push(
            Transition(
                state=state.astype(np.float32),
                action=action,
                reward=float(reward),
                next_state=next_state.astype(np.float32),
                done=done,
            )
        )

    def update(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient update.

        Returns
        -------
        float | None — loss value, or None if buffer not yet ready
        """
        if len(self.replay_buffer) < self.min_buffer_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size)

        states      = torch.FloatTensor(batch.states).to(self.device)
        actions     = torch.LongTensor(batch.actions).unsqueeze(1).to(self.device)
        rewards     = torch.FloatTensor(batch.rewards).to(self.device)
        next_states = torch.FloatTensor(batch.next_states).to(self.device)
        dones       = torch.FloatTensor(batch.dones).to(self.device)

        # Current Q values
        current_q = self.online_net(states).gather(1, actions).squeeze(1)

        # Target Q values (no grad through target net)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        loss_val = float(loss.item())
        self._episode_losses.append(loss_val)
        self.total_steps += 1

        # Periodic target network sync
        if self.total_steps % self.target_update_freq == 0:
            self._sync_target()
            logger.debug("Target network synced at step %d", self.total_steps)

        return loss_val

    def end_episode(self) -> DQNEpisodeRecord:
        """Finalise episode: step epsilon scheduler, return record."""
        self.total_episodes += 1
        avg_loss = float(np.mean(self._episode_losses)) if self._episode_losses else 0.0

        record = DQNEpisodeRecord(
            episode=self.total_episodes,
            total_reward=0.0,       # caller fills in
            avg_loss=avg_loss,
            n_steps=len(self._episode_losses),
            epsilon=self.epsilon_scheduler.epsilon,
        )

        self.epsilon_scheduler.step()
        self._episode_losses = []
        return record

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, env, n_episodes: int = 10) -> dict:
        """Greedy evaluation — no exploration, no Q updates."""
        import numpy as np
        rewards, service_levels = [], []

        self.online_net.eval()
        for _ in range(n_episodes):
            state, _ = env.reset()
            state_vec = self._encode_state(env, state)
            total_reward = 0.0
            terminated = False

            while not terminated:
                action = self.select_action(state_vec, training=False)
                next_state, reward, terminated, _, _ = env.step(action)
                total_reward += reward
                state_vec = self._encode_state(env, next_state)
                state = next_state

            rewards.append(total_reward)
            service_levels.append(env.metrics.avg_service_level)

        self.online_net.train()
        return {
            "eval_mean_reward":        float(np.mean(rewards)),
            "eval_std_reward":         float(np.std(rewards)),
            "eval_min_reward":         float(np.min(rewards)),
            "eval_max_reward":         float(np.max(rewards)),
            "eval_mean_service_level": float(np.mean(service_levels)),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """Save online network weights, optimizer state, and metadata."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({
            "online_net":    self.online_net.state_dict(),
            "target_net":    self.target_net.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "total_steps":   self.total_steps,
            "total_episodes": self.total_episodes,
            "epsilon":       self.epsilon_scheduler.epsilon,
            "state_dim":     self.state_dim,
            "n_actions":     self.n_actions,
        }, directory / "dqn_checkpoint.pt")
        logger.info(
            "DQN checkpoint saved | ep=%d steps=%d ε=%.3f",
            self.total_episodes, self.total_steps, self.epsilon_scheduler.epsilon,
        )

    def load(self, directory: str | Path) -> None:
        """Load a previously saved DQN checkpoint."""
        directory = Path(directory)
        ckpt = torch.load(directory / "dqn_checkpoint.pt", map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_steps    = ckpt["total_steps"]
        self.total_episodes = ckpt["total_episodes"]
        self.epsilon_scheduler.epsilon = ckpt["epsilon"]
        logger.info("DQN loaded from %s", directory)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sync_target(self) -> None:
        """Hard-copy online network weights into target network."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    @staticmethod
    def _encode_state(env, state) -> np.ndarray:
        """
        Convert env state (tuple or ndarray) to a flat float32 vector.
        Works whether the env returns a tuple (tabular) or array (DQN).
        """
        if isinstance(state, np.ndarray):
            return state.astype(np.float32)
        # Tabular tuple → float array
        return np.array(state, dtype=np.float32)

    def __repr__(self) -> str:
        return (
            f"DQNAgent(state_dim={self.state_dim}, n_actions={self.n_actions}, "
            f"episodes={self.total_episodes}, steps={self.total_steps}, "
            f"ε={self.epsilon_scheduler.epsilon:.3f})"
        )
