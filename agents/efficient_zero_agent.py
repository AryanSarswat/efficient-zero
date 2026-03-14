import copy
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple

from models.efficientzero_net import EfficientZeroNet, scalar_to_support, support_to_scalar
from utils.replay_buffer import ReplayBuffer, GameHistory
from utils.mcts import MCTS


class ScaleGradient(torch.autograd.Function):
    """Scale gradients during backward pass without affecting the forward pass.

    Used to apply the MuZero 0.5 gradient scaling on hidden states across
    the dynamics unroll, preventing gradient explosion over many steps.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


def scale_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    return ScaleGradient.apply(x, scale)


class EfficientZeroAgent:
    def __init__(self, config):
        self.config = config
        self.network = EfficientZeroNet(config)
        # Target network: EMA-free periodic sync; used only for consistency loss targets
        self.target_network = copy.deepcopy(self.network)
        for p in self.target_network.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.replay_buffer = ReplayBuffer(config.buffer_size, config)
        self.mcts = MCTS(self.network, config)
        self.train_steps = 0

    def act(
        self,
        observation: np.ndarray,
        legal_actions: List[int],
        temperature: float = 1.0,
        env=None,
    ) -> Tuple[int, np.ndarray, float]:
        """Select an action using MCTS.

        If env is provided, MCTS derives legal actions at each node from the env state.

        Returns:
            action: selected action index
            policy: full action_size policy vector (0 for illegal actions)
            root_value: MCTS root value estimate
        """
        self.network.eval()
        root_state = None
        transition_fn = None
        legal_actions_fn = None
        if env is not None:
            root_state = env.state
            transition_fn = env.step_state
            legal_actions_fn = env.legal_actions

        visit_counts, action_probs, root_value = self.mcts.run(
            observation,
            legal_actions,
            root_state=root_state,
            transition_fn=transition_fn,
            legal_actions_fn=legal_actions_fn,
        )

        # Build full policy vector
        policy = np.zeros(self.config.action_size, dtype=np.float32)
        for a, prob in action_probs.items():
            policy[a] = prob

        if temperature == 0:
            action = max(visit_counts.items(), key=lambda x: x[1])[0]
        else:
            actions = list(action_probs.keys())
            probs = np.array(list(action_probs.values()), dtype=np.float64)
            probs /= probs.sum()  # Re-normalize to avoid floating point issues
            action = int(np.random.choice(actions, p=probs))

        return action, policy, root_value

    def train_step(self) -> dict:
        """One training step: sample a batch, compute 4 losses, and update.

        Losses:
          - Value loss: cross-entropy between predicted value logits and TD-target support
          - Policy loss: cross-entropy with MCTS soft target policy
          - Reward loss: cross-entropy between predicted reward logits and actual reward support
          - Consistency loss: cosine similarity between online prediction and target projection
        """
        if len(self.replay_buffer) < self.config.min_buffer_size:
            return {}

        self.network.train()

        batch = self.replay_buffer.sample_batch(self.config.batch_size)
        obs = batch["observations"]
        next_obs = batch["next_observations"]   # (batch, num_unroll_steps, obs_size)
        actions = batch["actions"]              # (batch, num_unroll_steps)
        target_rewards = batch["target_rewards"]
        target_policies = batch["target_policies"]
        target_values = batch["target_values"]  # (batch, num_unroll_steps+1)
        masks = batch["masks"]                  # (batch, num_unroll_steps)
        weights = batch["weights"]
        indices = batch["indices"]

        vs = self.config.value_support_size
        batch_size = obs.shape[0]

        # --- Initial inference at t=0 ---
        hidden, _, policy_logits, value_logits, reward_context = (
            self.network.initial_inference(obs)
        )
        init_value_logits = value_logits.detach()  # Save for priority update

        # Value loss at t=0 (always unmasked)
        val_target_0 = scalar_to_support(target_values[:, 0], vs)
        value_loss = -(val_target_0 * F.log_softmax(value_logits, dim=-1)).sum(-1)

        device = value_loss.device
        policy_loss = torch.zeros(batch_size, device=device)
        reward_loss = torch.zeros(batch_size, device=device)
        consistency_loss = torch.zeros(batch_size, device=device)

        # --- Unroll dynamics for num_unroll_steps ---
        current_hidden = hidden
        for k in range(self.config.num_unroll_steps):
            mask = masks[:, k]  # (batch,)

            # Apply 0.5 gradient scaling on hidden state (MuZero trick)
            scaled_hidden = scale_gradient(current_hidden, 0.5)

            next_hidden, reward_logits, policy_logits, value_logits, reward_context = (
                self.network.recurrent_inference(scaled_hidden, actions[:, k], reward_context)
            )

            # Policy loss: cross-entropy with soft MCTS targets
            log_probs = F.log_softmax(policy_logits, dim=-1)
            pol_loss = -(target_policies[:, k] * log_probs).sum(-1) * mask
            policy_loss = policy_loss + pol_loss

            # Value loss
            val_target = scalar_to_support(target_values[:, k + 1], vs)
            val_loss = -(val_target * F.log_softmax(value_logits, dim=-1)).sum(-1) * mask
            value_loss = value_loss + val_loss

            # Reward loss
            rew_target = scalar_to_support(target_rewards[:, k], vs)
            rew_loss = -(rew_target * F.log_softmax(reward_logits, dim=-1)).sum(-1) * mask
            reward_loss = reward_loss + rew_loss

            # Consistency loss: online prediction vs. target network's projection
            with torch.no_grad():
                target_obs_k = next_obs[:, k]  # (batch, obs_size)
                target_hidden = self.target_network.representation_net(
                    target_obs_k.view(batch_size, -1)
                )
                target_proj = self.target_network.project(target_hidden)

            online_proj = self.network.predict_projection(
                self.network.project(next_hidden)
            )
            cos_sim = F.cosine_similarity(online_proj, target_proj, dim=-1)
            cons_loss = (-cos_sim) * mask
            consistency_loss = consistency_loss + cons_loss

            current_hidden = next_hidden

        # Weighted combination of losses
        total_loss = (
            self.config.value_loss_coeff * value_loss
            + self.config.policy_loss_coeff * policy_loss
            + self.config.reward_loss_coeff * reward_loss
            + self.config.consistency_coeff * consistency_loss
        )
        # Apply importance sampling weights from PER
        total_loss = (total_loss * weights).mean()

        self.optimizer.zero_grad()
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.network.parameters(), self.config.max_grad_norm
        ).item()
        self.optimizer.step()

        # Update priorities using pre-update value prediction errors
        pred_values = support_to_scalar(init_value_logits, vs)
        td_errors = (pred_values - target_values[:, 0]).abs().detach().cpu().numpy()
        self.replay_buffer.update_priorities(indices, td_errors)

        self.train_steps += 1
        if self.train_steps % self.config.target_net_update_freq == 0:
            self.target_network.load_state_dict(self.network.state_dict())

        return {
            "value_loss": value_loss.mean().item(),
            "policy_loss": policy_loss.mean().item(),
            "reward_loss": reward_loss.mean().item(),
            "consistency_loss": consistency_loss.mean().item(),
            "total_loss": total_loss.item(),
            "grad_norm": grad_norm,
            "mean_td_error": float(td_errors.mean()),
            "max_priority": self.replay_buffer.max_priority,
        }

    def update(self, game_history: GameHistory):
        """Store a completed game in the replay buffer."""
        self.replay_buffer.save_game(game_history)

    def save(self, path: str):
        torch.save(
            {
                "network": self.network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "train_steps": self.train_steps,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path)
        self.network.load_state_dict(checkpoint["network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.train_steps = checkpoint["train_steps"]
