# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Commands

```bash
# Run training
python -m scripts.train

# Run MCTS correctness tests + throughput benchmark
python -m utils.test_mcts

# Smoke-test the chess environment standalone
python -m environments.chess_env

# Install dependencies (venv is already at .venv/)
.venv/bin/pip install -r requirements.txt
```

All scripts must be run from the repo root so that module imports resolve correctly (e.g., `from configs.default_config import Config`). There is no `setup.py` or `pyproject.toml`.

## Architecture

This is an implementation of the **EfficientZero** paper (arxiv 2111.00210) using chess (via `pgx`) as the environment.

### Data flow

```
ChessEnvironment  →  EfficientZeroAgent.act()
                          └─ MCTS.run()
                               ├─ initial_inference()   [representation + prediction]
                               └─ recurrent_inference() [dynamics + reward transformer + prediction]
                    ↓
               GameHistory  →  ReplayBuffer.save_game()
                    ↓
               agent.train_step()
                    ├─ initial_inference(obs)
                    ├─ for k in unroll_steps:
                    │    recurrent_inference(hidden, action, reward_context)
                    │    + consistency loss vs. target_network.representation_net(next_obs)
                    └─ PER priority update
```

### Key design decisions

**`models/efficientzero_net.py`**
- `scalar_to_support(x, support_size)` / `support_to_scalar(logits, support_size)`: Convert between scalar values and categorical distributions over `[-support_size, support_size]` (601 bins at default). `scalar_to_support` returns a probability distribution (target); `support_to_scalar` takes raw logits and applies softmax internally. **Do not compose them directly** — that roundtrip only works if you pass `log(probs)` as logits.
- Action conditioning uses a learned `nn.Embedding` (not one-hot), added element-wise to the hidden state before `dynamics_net`.
- Reward is predicted by a `TransformerEncoder` over a rolling context of hidden states (not a scalar from dynamics_net). The context is capped at `num_unroll_steps` length.
- `initial_inference` returns `(hidden, reward_logits, policy_logits, value_logits, reward_context)` — 5 values. `recurrent_inference` takes `(hidden, action, reward_context)` and returns the same 5-tuple with the updated context.

**`utils/mcts.py`**
- `MCTS.run()` returns `(visit_counts, action_probs, root_value)` — a **3-tuple** (not 2). Callers must unpack all three.
- Each `Node` stores `hidden_state` and `reward_context` (the Transformer context at that node's depth).
- Virtual losses: before each leaf selection, `_add_virtual_loss(path)` temporarily increments visit counts and decrements value sums along the path. `_remove_virtual_loss(path)` undoes this before real backpropagation. This prevents multiple parallel simulations from selecting the same unexpanded leaf.
- `_ucb_select` normalizes Q-values via `MinMaxStats.normalize()` before computing UCB scores.

**`utils/replay_buffer.py`**
- Stores `GameHistory` objects (full trajectories), not individual transitions. `GameHistory.observations` has length `T+1` (initial obs + one per action); `actions`, `rewards`, `policies`, `root_values` all have length `T`.
- `sample_batch()` returns a dict with importance-sampling `weights` and `indices` (list of `(game_idx, pos, flat_idx)` tuples) for `update_priorities()`.
- Value targets are k-step bootstrapped (not TD-lambda despite the config field name): `G = Σ γ^n r_{t+n} + γ^K V(s_{t+K})` where K = `td_steps`.

**`agents/efficient_zero_agent.py`**
- `act()` sets `network.eval()`, `train_step()` sets `network.train()`. Both must be called in the right order since `BatchNorm1d` in the projection head behaves differently in each mode.
- Gradient scaling: `scale_gradient(hidden, 0.5)` is applied to the hidden state at each unroll step before `recurrent_inference`. This is a `torch.autograd.Function` that passes through in the forward pass but multiplies gradients by 0.5 in the backward pass.
- The `target_network` is only used for consistency loss targets. Its parameters are frozen (`requires_grad_(False)`) and synced from `network` every `target_net_update_freq` train steps.

**`utils/test_mcts.py`**
- The correctness tests in this file use the **old API** (2-return `mcts.run()`, 3-arg `_create_root_node`, 4-return `recurrent_inference`). They will fail against the current implementation and need updating before being used.

## Config

All hyperparameters live in `configs/default_config.py` as class attributes on `Config`. No argparse; to experiment, subclass `Config` or mutate attributes after instantiation.

Notable values:
- `value_support_size = 300` — support range is `[-300, 300]`, 601 bins. Categorical reward/value everywhere.
- `num_unroll_steps = 5` — dynamics unroll length during training and max reward-context window.
- `min_buffer_size = 128` — `train_step()` is a no-op (returns `{}`) until the buffer reaches this size.
