import pgx
from pgx import State
from typing import Tuple, Dict, Any, Optional
import numpy as np
import jax


class ChessEnvironment:
    def __init__(self, game_name: str = "chess", seed: int = 0):
        self.game_name = game_name
        self.env = pgx.make(game_name)
        self._key = jax.random.key(seed)
        self.state: Optional[State] = None

    def reset(self) -> np.ndarray:
        """Reset the environment and return initial observation."""
        self.state = self.env.init(self._key)
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Take a step in the environment."""
        self.state = self.env.step(self.state, action)
        reward = float(self.state.rewards[0])
        done = bool(self.state.terminated or self.state.truncated)
        obs = self._get_obs()
        info = {}
        return obs, reward, done, info

    def step_state(self, state: State, action: int) -> State:
        """Pure transition: return next state without touching internal state."""
        return self.env.step(state, action)

    def _get_obs(self) -> np.ndarray:
        """Convert the current state to an observation."""
        return np.array(self.state.observation)

    def legal_actions(self, state: Optional[State] = None) -> list:
        """Return legal actions in the given state (or current state if None)."""
        state = self.state if state is None else state
        if state is None:
            return []
        mask = state.legal_action_mask
        return list(np.where(mask == 1)[0])

    def action_space_size(self) -> int:
        """Return the size of the action space."""
        return self.env.num_actions


if __name__ == "__main__":
    # Test the chess environment
    print("Testing Chess Environment...")
    env = ChessEnvironment()

    # Reset environment
    obs = env.reset()
    print(f"Initial observation shape: {obs.shape}")
    print(f"Action space size: {env.action_space_size()}")

    # Print initial legal actions
    legal_actions = env.legal_actions()
    print(f"Number of legal actions: {len(legal_actions)}")
    if len(legal_actions) > 0:
        print(f"First few legal actions: {legal_actions[:5]}")

    # Play a few random moves
    done = False
    step_count = 0
    max_steps = 10

    print("\nPlaying random moves...")
    while not done and step_count < max_steps:
        # Get legal actions
        legal_actions = env.legal_actions()
        if not legal_actions:
            print("No legal actions available!")
            break

        # Choose a random legal action
        import random

        action = random.choice(legal_actions)

        # Take step
        obs, reward, done, info = env.step(action)
        step_count += 1

        print(f"Step {step_count}: Action={action}, Reward={reward:.2f}, Done={done}")

        if done:
            print("Game ended!")
            break

    print(f"\nTest completed after {step_count} steps.")
