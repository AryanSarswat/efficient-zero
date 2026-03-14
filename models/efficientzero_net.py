import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict


def scalar_to_support(x: torch.Tensor, support_size: int) -> torch.Tensor:
    """Convert scalar values to a categorical distribution over a discrete support.

    The support is [-support_size, support_size] with 2*support_size+1 bins.
    Uses linear interpolation between adjacent integer bins (phi transform from MuZero).

    Args:
        x: (...) arbitrary-shape scalar tensor
        support_size: half-range of the support

    Returns:
        (..., 2*support_size+1) probability distribution
    """
    x = x.clamp(-support_size, support_size)
    x_low = x.floor().long()
    x_high = x.ceil().long()
    p_high = x - x_low.float()
    p_low = 1.0 - p_high

    num_bins = 2 * support_size + 1
    target = torch.zeros(*x.shape, num_bins, device=x.device)

    x_low_idx = (x_low + support_size).clamp(0, num_bins - 1)
    x_high_idx = (x_high + support_size).clamp(0, num_bins - 1)

    target.scatter_add_(-1, x_low_idx.unsqueeze(-1), p_low.unsqueeze(-1))
    target.scatter_add_(-1, x_high_idx.unsqueeze(-1), p_high.unsqueeze(-1))

    return target


_SUPPORT_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _get_support(
    logits: torch.Tensor, support_size: int
) -> torch.Tensor:
    key = (support_size, logits.device, logits.dtype)
    support = _SUPPORT_CACHE.get(key)
    expected_bins = 2 * support_size + 1
    if support is None or support.numel() != expected_bins:
        support = torch.arange(
            -support_size,
            support_size + 1,
            dtype=logits.dtype,
            device=logits.device,
        )
        _SUPPORT_CACHE[key] = support
    return support


def support_to_scalar(logits: torch.Tensor, support_size: int) -> torch.Tensor:
    """Convert categorical logits back to scalar expectation.

    Args:
        logits: (..., 2*support_size+1)
        support_size: half-range of the support

    Returns:
        (...) scalar values
    """
    probs = torch.softmax(logits, dim=-1)
    support = _get_support(logits, support_size)
    return (probs * support).sum(dim=-1)


class EfficientZeroNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        h = config.hidden_size
        a = config.action_size
        vs = config.value_support_size
        num_bins = 2 * vs + 1
        proj_size = config.projection_size
        pred_size = config.prediction_head_size

        # Representation: obs -> hidden
        self.representation_net = nn.Sequential(
            nn.Linear(config.observation_size, h),
            nn.ReLU(),
            nn.Linear(h, h),
        )

        # Action embedding replaces one-hot; element-wise add with hidden state
        self.action_embedding = nn.Embedding(a, h)

        # Dynamics: (hidden + action_emb) -> next_hidden
        self.dynamics_net = nn.Sequential(
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, h),
        )

        # Reward transformer: context of hidden states -> reward logits
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=config.reward_transformer_heads,
            dim_feedforward=config.lstm_hidden_size * 4,
            batch_first=True,
        )
        self.reward_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.reward_transformer_layers,
        )
        self.reward_head = nn.Linear(h, num_bins)

        # Prediction: hidden -> (policy_logits, value_logits)
        self.prediction_net = nn.Sequential(
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, a + num_bins),
        )

        # Projection head (for consistency loss — target side, no grad)
        self.projection_head = nn.Sequential(
            nn.Linear(h, proj_size),
            nn.BatchNorm1d(proj_size),
            nn.ReLU(),
            nn.Linear(proj_size, proj_size),
        )

        # Prediction head (online side — predicts the target projection)
        self.prediction_head_net = nn.Sequential(
            nn.Linear(proj_size, pred_size),
            nn.BatchNorm1d(pred_size),
            nn.ReLU(),
            nn.Linear(pred_size, proj_size),
        )

    def prediction(
        self, hidden_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output = self.prediction_net(hidden_state)
        policy_logits = output[:, : self.config.action_size]
        value_logits = output[:, self.config.action_size :]
        return policy_logits, value_logits

    def project(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.projection_head(hidden_state)

    def predict_projection(self, projection: torch.Tensor) -> torch.Tensor:
        return self.prediction_head_net(projection)

    def initial_inference(
        self, observation: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """observation -> (hidden, reward_logits, policy_logits, value_logits, reward_context)

        reward_logits are zeros at the initial step (no preceding action).
        reward_context is the hidden state unsqueezed as a length-1 sequence.
        """
        obs = observation.view(observation.shape[0], -1)
        hidden = self.representation_net(obs)
        policy_logits, value_logits = self.prediction(hidden)

        num_bins = 2 * self.config.value_support_size + 1
        reward_logits = torch.zeros(hidden.shape[0], num_bins, device=hidden.device)
        reward_context = hidden.unsqueeze(1)  # (batch, 1, hidden_size)

        return hidden, reward_logits, policy_logits, value_logits, reward_context

    def recurrent_inference(
        self,
        hidden_state: torch.Tensor,
        action: torch.Tensor,
        reward_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(hidden, action, reward_context) -> (next_hidden, reward_logits, policy_logits, value_logits, next_reward_context)

        reward_context: (batch, seq_len, hidden_size) — sequence of past hidden states
        """
        action_emb = self.action_embedding(action)
        next_hidden = self.dynamics_net(hidden_state + action_emb)

        # Append next_hidden to context, truncate to num_unroll_steps
        next_reward_context = torch.cat(
            [reward_context, next_hidden.unsqueeze(1)], dim=1
        )
        max_len = self.config.num_unroll_steps
        if next_reward_context.shape[1] > max_len:
            next_reward_context = next_reward_context[:, -max_len:, :]

        transformer_out = self.reward_transformer(next_reward_context)
        reward_logits = self.reward_head(transformer_out[:, -1, :])

        policy_logits, value_logits = self.prediction(next_hidden)

        return next_hidden, reward_logits, policy_logits, value_logits, next_reward_context
