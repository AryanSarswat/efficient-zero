import numpy as np
import torch
from typing import List, Tuple, Optional


class GameHistory:
    """Stores a complete game trajectory for training."""

    def __init__(self):
        self.observations: List[np.ndarray] = []   # len T+1 (initial + one per action)
        self.actions: List[int] = []               # len T
        self.rewards: List[float] = []             # len T
        self.policies: List[np.ndarray] = []       # len T (full action_size vectors)
        self.root_values: List[float] = []         # len T (MCTS root values)

    def __len__(self) -> int:
        return len(self.actions)


class ReplayBuffer:
    """Game-history replay buffer with prioritized experience replay (PER)."""

    def __init__(self, capacity: int, config):
        self.capacity = capacity
        self.config = config
        self.games: List[GameHistory] = []
        # Per-game, per-position priority arrays
        self.priorities: List[np.ndarray] = []
        self.max_priority = 1.0

    def save_game(self, game: GameHistory):
        """Store a completed game, evicting oldest if at capacity."""
        if len(self.games) >= self.capacity:
            self.games.pop(0)
            self.priorities.pop(0)
        self.games.append(game)
        # Initialize all positions in this game with max priority
        T = len(game)
        if T > 0:
            self.priorities.append(np.full(T, self.max_priority, dtype=np.float32))

    def _get_flat_priorities(self) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Return (flat_priorities, [(game_idx, pos), ...]) for all stored positions."""
        all_prios = []
        all_indices = []
        for g_idx, prio_arr in enumerate(self.priorities):
            for pos, p in enumerate(prio_arr):
                all_prios.append(p)
                all_indices.append((g_idx, pos))
        return np.array(all_prios, dtype=np.float32), all_indices

    def sample_batch(self, batch_size: int) -> dict:
        """Sample a batch of positions using prioritized sampling.

        Returns a dict of batched tensors:
          observations:      (batch, obs_size)
          next_observations: (batch, num_unroll_steps, obs_size)
          actions:           (batch, num_unroll_steps) long
          target_rewards:    (batch, num_unroll_steps)
          target_policies:   (batch, num_unroll_steps, action_size)
          target_values:     (batch, num_unroll_steps + 1)
          masks:             (batch, num_unroll_steps) — 0 for padded steps
          weights:           (batch,) — importance sampling weights
          indices:           list of (game_idx, pos, flat_idx) for priority updates
        """
        alpha = self.config.priority_alpha
        beta = self.config.priority_beta

        all_prios, all_indices = self._get_flat_priorities()
        probs = all_prios ** alpha
        probs /= probs.sum()

        N = len(probs)
        replace = N < batch_size
        sampled_flat = np.random.choice(N, size=batch_size, p=probs, replace=replace)

        # Importance sampling weights: w = (1 / (N * P))^beta, normalized
        weights = (N * probs[sampled_flat]) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        obs_list, next_obs_list, actions_list = [], [], []
        rewards_list, policies_list, values_list, masks_list = [], [], [], []
        sample_indices = []

        for i, flat_idx in enumerate(sampled_flat):
            g_idx, pos = all_indices[flat_idx]
            game = self.games[g_idx]
            T = len(game)

            obs_list.append(game.observations[pos].flatten())

            value_targets = self._compute_value_targets(game, pos)
            values_list.append(value_targets)

            step_obs, step_actions, step_rewards, step_policies, step_masks = (
                [], [], [], [], []
            )
            obs_size = game.observations[0].flatten().shape[0]

            for k in range(self.config.num_unroll_steps):
                t = pos + k
                if t < T:
                    step_obs.append(game.observations[t + 1].flatten())
                    step_actions.append(game.actions[t])
                    step_rewards.append(game.rewards[t])
                    step_policies.append(game.policies[t])
                    step_masks.append(1.0)
                else:
                    step_obs.append(np.zeros(obs_size, dtype=np.float32))
                    step_actions.append(0)
                    step_rewards.append(0.0)
                    step_policies.append(
                        np.ones(self.config.action_size, dtype=np.float32)
                        / self.config.action_size
                    )
                    step_masks.append(0.0)

            next_obs_list.append(np.stack(step_obs))
            actions_list.append(step_actions)
            rewards_list.append(step_rewards)
            policies_list.append(np.stack(step_policies))
            masks_list.append(step_masks)
            sample_indices.append((g_idx, pos, flat_idx))

        return {
            "observations": torch.FloatTensor(np.stack(obs_list)),
            "next_observations": torch.FloatTensor(np.stack(next_obs_list)),
            "actions": torch.LongTensor(np.array(actions_list)),
            "target_rewards": torch.FloatTensor(np.array(rewards_list)),
            "target_policies": torch.FloatTensor(np.stack(policies_list)),
            "target_values": torch.FloatTensor(np.array(values_list)),
            "masks": torch.FloatTensor(np.array(masks_list)),
            "weights": torch.FloatTensor(weights),
            "indices": sample_indices,
        }

    def _compute_value_targets(
        self, game: GameHistory, pos: int
    ) -> List[float]:
        """Compute k-step bootstrapped value targets for num_unroll_steps+1 positions.

        target_value(t) = sum_{n=0}^{td_steps-1} gamma^n * r_{t+n}
                        + gamma^{td_steps} * V(s_{t+td_steps})
        """
        T = len(game)
        td_steps = self.config.td_steps
        gamma = self.config.discount
        targets = []

        for k in range(self.config.num_unroll_steps + 1):
            t = pos + k
            if t >= T:
                targets.append(0.0)
                continue

            G = 0.0
            for n in range(td_steps):
                if t + n >= T:
                    break
                G += (gamma ** n) * game.rewards[t + n]

            bootstrap_t = t + td_steps
            if bootstrap_t < T:
                G += (gamma ** td_steps) * game.root_values[bootstrap_t]

            targets.append(G)

        return targets

    def update_priorities(
        self,
        indices: List[Tuple[int, int, int]],
        td_errors: np.ndarray,
    ):
        """Update priorities for sampled positions based on TD errors."""
        for (g_idx, pos, flat_idx), err in zip(indices, td_errors):
            if g_idx < len(self.priorities) and pos < len(self.priorities[g_idx]):
                new_prio = float(abs(err)) + 1e-6
                self.priorities[g_idx][pos] = new_prio
                self.max_priority = max(self.max_priority, new_prio)

    def __len__(self) -> int:
        return sum(len(g) for g in self.games)
