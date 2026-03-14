import numpy as np
import wandb
from collections import deque
from agents.efficient_zero_agent import EfficientZeroAgent
from environments.chess_env import ChessEnvironment
from configs.default_config import Config
from utils.replay_buffer import GameHistory

# Numeric encoding for wandb charting
OUTCOME_SCORE = {"win": 1, "draw": 0, "loss": -1}


def config_to_dict(config) -> dict:
    """Extract all Config class attributes as a flat dict for wandb."""
    merged = {**vars(type(config)), **vars(config)}
    return {k: v for k, v in merged.items() if not k.startswith("_") and not callable(v)}


def policy_entropy(policy: np.ndarray) -> float:
    """Shannon entropy of a policy distribution (in nats)."""
    p = policy[policy > 0]
    return float(-np.sum(p * np.log(p)))


def game_outcome(episode_reward: float) -> str:
    """Map final episode reward to win/draw/loss label for chess."""
    if episode_reward > 0.5:
        return "win"
    elif episode_reward < -0.5:
        return "loss"
    return "draw"


def main():
    config = Config()

    env = ChessEnvironment(game_name=config.game_name)
    initial_obs = env.reset()
    config.observation_size = int(np.prod(initial_obs.shape))
    config.action_size = env.action_space_size()

    wandb.init(
        project="efficientzero-chess",
        config=config_to_dict(config),
        notes="EfficientZero with Transformer reward predictor, categorical value/reward support",
    )

    agent = EfficientZeroAgent(config)

    # Rolling windows for win/draw/loss rates (last 100 completed games)
    outcome_window: deque = deque(maxlen=100)
    episode_lengths: deque = deque(maxlen=100)
    episode_rewards: deque = deque(maxlen=100)

    total_steps = 0  # environment steps across all episodes

    for episode in range(config.max_episodes):
        observation = env.reset()
        done = False
        episode_reward = 0.0

        game_history = GameHistory()
        game_history.observations.append(observation.flatten())

        # Per-episode accumulators for MCTS diagnostics
        root_values = []
        step_policy_entropies = []
        step_legal_action_counts = []

        while not done:
            legal_actions = env.legal_actions()
            if not legal_actions:
                break

            action, policy, root_value = agent.act(
                observation, legal_actions, config.temperature, env=env
            )
            step_policy_entropies.append(policy_entropy(policy))
            step_legal_action_counts.append(len(legal_actions))
            root_values.append(float(root_value))

            next_observation, reward, done, info = env.step(action)

            game_history.actions.append(action)
            game_history.rewards.append(float(reward))
            game_history.policies.append(policy)
            game_history.root_values.append(float(root_value))
            game_history.observations.append(next_observation.flatten())

            observation = next_observation
            episode_reward += reward
            total_steps += 1

        game_length = len(game_history)
        outcome = game_outcome(episode_reward)
        outcome_window.append(outcome)
        episode_lengths.append(game_length)
        episode_rewards.append(episode_reward)

        # Store completed game and train
        agent.update(game_history)
        losses = agent.train_step()

        # ── Rolling stats: compute once, reuse for both wandb and console ─
        wins = draws = losses_count = n = None
        if len(outcome_window) >= 10:
            n = len(outcome_window)
            wins = outcome_window.count("win")
            draws = outcome_window.count("draw")
            losses_count = outcome_window.count("loss")

        # ── Episode metrics ────────────────────────────────────────────────
        episode_log = {
            "episode": episode,
            "total_env_steps": total_steps,
            "episode/reward": episode_reward,
            "episode/length": game_length,
            "episode/outcome": OUTCOME_SCORE[outcome],
            "episode/root_value_mean": float(np.mean(root_values)) if root_values else 0.0,
            "episode/root_value_std": float(np.std(root_values)) if root_values else 0.0,
            "episode/policy_entropy_mean": float(np.mean(step_policy_entropies)) if step_policy_entropies else 0.0,
            "episode/avg_legal_actions": float(np.mean(step_legal_action_counts)) if step_legal_action_counts else 0.0,
        }

        if wins is not None:
            episode_log.update({
                "stats/win_rate": wins / n,
                "stats/draw_rate": draws / n,
                "stats/loss_rate": losses_count / n,
                "stats/mean_episode_reward": float(np.mean(episode_rewards)),
                "stats/mean_episode_length": float(np.mean(episode_lengths)),
            })

        # ── Replay buffer health ───────────────────────────────────────────
        episode_log["buffer/size"] = len(agent.replay_buffer)
        episode_log["buffer/num_games"] = len(agent.replay_buffer.games)

        # ── Training metrics (only when training has started) ─────────────
        if losses:
            episode_log.update({
                "train/total_loss": losses["total_loss"],
                "train/value_loss": losses["value_loss"],
                "train/policy_loss": losses["policy_loss"],
                "train/reward_loss": losses["reward_loss"],
                "train/consistency_loss": losses["consistency_loss"],
                "train/grad_norm": losses["grad_norm"],
                "train/mean_td_error": losses["mean_td_error"],
                "train/max_priority": losses["max_priority"],
                "train/train_steps": agent.train_steps,
            })

        wandb.log(episode_log)

        # ── Console output ─────────────────────────────────────────────────
        if episode % 10 == 0:
            win_str = (
                f"  W/D/L: {wins/n:.0%}/{draws/n:.0%}/{losses_count/n:.0%}"
                if wins is not None else ""
            )
            print(
                f"Ep {episode:4d} | reward {episode_reward:+.1f} | "
                f"len {game_length:3d} | buf {len(agent.replay_buffer):5d}{win_str}"
            )
            if losses:
                print(
                    f"  loss total={losses['total_loss']:.4f}  "
                    f"value={losses['value_loss']:.4f}  "
                    f"policy={losses['policy_loss']:.4f}  "
                    f"reward={losses['reward_loss']:.4f}  "
                    f"consist={losses['consistency_loss']:.4f}  "
                    f"‖g‖={losses['grad_norm']:.3f}"
                )

    wandb.finish()


if __name__ == "__main__":
    main()
