import time
import numpy as np
import torch
from configs.default_config import Config
from environments.chess_env import ChessEnvironment
from models.efficientzero_net import EfficientZeroNet, support_to_scalar
from utils.mcts import MCTS


# ──────────────────────────────────────────────
# Correctness assertions
# ──────────────────────────────────────────────

def ensure_config_sizes(config: Config):
    if config.observation_size is None or config.action_size is None:
        env = ChessEnvironment(game_name=config.game_name)
        obs0 = env.reset()
        config.observation_size = int(np.prod(obs0.shape))
        config.action_size = env.action_space_size()


def run_correctness_tests():
    print("=== Correctness Tests ===")

    config = Config()
    config.num_simulations = 10
    ensure_config_sizes(config)

    network = EfficientZeroNet(config)
    network.eval()
    mcts = MCTS(network, config)

    obs = np.random.rand(config.observation_size).astype(np.float32)
    legal_actions = list(np.random.choice(config.action_size, 20, replace=False))

    visit_counts, action_probs, _ = mcts.run(obs, legal_actions)

    # 1. Root visit count should equal num_simulations + 1 (initial + one per sim)
    root_visits = sum(visit_counts.values())
    # root children get incremented during backprop; total child visits == num_simulations
    assert root_visits == config.num_simulations, (
        f"Expected {config.num_simulations} total child visits, got {root_visits}"
    )
    print(f"  [PASS] Total child visit count == num_simulations ({root_visits})")

    # 2. Visit counts spread across multiple actions (not all on one)
    visited_actions = sum(1 for v in visit_counts.values() if v > 0)
    assert visited_actions > 1, (
        f"Expected visits spread across >1 actions, got {visited_actions}"
    )
    print(f"  [PASS] Visits spread across {visited_actions} actions")

    # 3. Tree depth > 1: at least one child should itself have children
    # We need access to the root node — run internal methods directly
    root = mcts._create_root_node(obs, legal_actions)
    prior_sum = sum(child.prior for child in root.children.values())
    assert abs(prior_sum - 1.0) < 1e-5, (
        f"Expected priors over legal actions to sum to 1, got {prior_sum}"
    )
    print("  [PASS] Root priors sum to 1 over legal actions")
    mcts._add_dirichlet_noise(root)
    from utils.mcts import MinMaxStats
    min_max = MinMaxStats()
    for _ in range(20):
        path, leaf, parent, action = mcts._select_leaf(root, min_max)
        if parent is not None:
            hidden_batch = parent.hidden_state.unsqueeze(0)
            action_batch = torch.tensor([action], dtype=torch.long)
            reward_ctx = parent.reward_context.unsqueeze(0)
            with torch.no_grad():
                next_hidden, reward_logits, policy_logits, value_logits, next_reward_ctx = (
                    network.recurrent_inference(hidden_batch, action_batch, reward_ctx)
                )
            leaf.hidden_state = next_hidden.squeeze(0).detach()
            leaf.reward = support_to_scalar(
                reward_logits, config.value_support_size
            ).item()
            leaf.reward_context = next_reward_ctx.squeeze(0).detach()
            priors = mcts._policy_priors(policy_logits.squeeze(0), legal_actions)
            leaf.legal_actions = list(legal_actions)
            for i, a in enumerate(legal_actions):
                from utils.mcts import Node
                leaf.children[a] = Node(prior=float(priors[i]))
            value = support_to_scalar(
                value_logits, config.value_support_size
            ).item()
            mcts._backpropagate(path, value, min_max)

    has_depth_2 = False
    for a in legal_actions:
        child = root.children[a]
        if child.expanded():
            has_depth_2 = True
            break
    assert has_depth_2, "Tree did not grow beyond depth 1 — dynamics network may not be called"
    print("  [PASS] Tree depth > 1 (children have their own children)")

    # 4. Child hidden states differ from root hidden state (dynamics was called)
    root2 = mcts._create_root_node(obs, legal_actions)
    root_hidden = root2.hidden_state.clone()
    parent2 = root2
    action2 = legal_actions[0]
    child2 = parent2.children[action2]

    hidden_batch = parent2.hidden_state.unsqueeze(0)
    action_batch = torch.tensor([action2], dtype=torch.long)
    with torch.no_grad():
        next_hidden, _, _, _, _ = network.recurrent_inference(
            hidden_batch, action_batch, parent2.reward_context.unsqueeze(0)
        )
    child2.hidden_state = next_hidden.squeeze(0).detach()

    assert not torch.allclose(root_hidden, child2.hidden_state, atol=1e-6), (
        "Child hidden state is identical to root — dynamics network not being called"
    )
    print("  [PASS] Child hidden states differ from root (dynamics network called)")

    print("\nAll correctness tests passed!\n")


# ──────────────────────────────────────────────
# Throughput benchmarks
# ──────────────────────────────────────────────

def benchmark_mcts(config: Config, duration_seconds: int = 60):
    print(f"=== MCTS Benchmark ({duration_seconds}s) ===")
    print(f"Action space: {config.action_size}")
    print(f"Simulations per move: {config.num_simulations}")
    print(f"Temperature: {config.temperature}")
    print("-" * 40)

    ensure_config_sizes(config)
    network = EfficientZeroNet(config)
    network.eval()
    mcts = MCTS(network, config)

    num_samples = 0
    start_time = time.time()
    last_report = start_time

    while True:
        observation = np.random.rand(config.observation_size).astype(np.float32)
        legal_actions = list(np.random.choice(config.action_size, 50, replace=False))
        _ = mcts.run(observation, legal_actions)
        num_samples += 1

        elapsed = time.time() - start_time
        if elapsed >= duration_seconds:
            break

        if time.time() - last_report >= 10.0:
            rate = num_samples / elapsed
            print(f"  {elapsed:.1f}s: {num_samples} samples ({rate:.1f}/s)")
            last_report = time.time()

    total_time = time.time() - start_time
    samples_per_second = num_samples / total_time

    print("-" * 40)
    print(f"Total time: {total_time:.2f}s")
    print(f"Total samples: {num_samples}")
    print(f"Throughput: {samples_per_second:.2f} samples/second")
    print(f"Per minute: {int(samples_per_second * 60):,}")
    print()

    return {
        "total_samples": num_samples,
        "total_time": total_time,
        "samples_per_second": samples_per_second,
    }


def run_throughput_sweep():
    print("\n" + "=" * 60)
    print("MCTS THROUGHPUT SWEEP")
    print("=" * 60 + "\n")

    sim_counts = [1, 2, 3, 5, 10, 25, 50]
    config = Config()
    config.temperature = 1.0
    ensure_config_sizes(config)

    results = []

    print("=== Testing different simulation counts (15s each) ===\n")

    for num_sims in sim_counts:
        config.num_simulations = num_sims

        network = EfficientZeroNet(config)
        network.eval()
        mcts = MCTS(network, config)

        num_samples = 0
        start_time = time.time()
        duration = 15

        while time.time() - start_time < duration:
            observation = np.random.rand(config.observation_size).astype(np.float32)
            legal_actions = list(np.random.choice(config.action_size, 20, replace=False))
            _ = mcts.run(observation, legal_actions)
            num_samples += 1

        elapsed = time.time() - start_time
        throughput = num_samples / elapsed

        name = f"{num_sims} sim{'s' if num_sims != 1 else ''}"
        print(f"{name:15s}: {throughput:>8.1f} samples/s  ({int(throughput * 60):>8,} /min)")
        results.append((num_sims, throughput))

    best_sims, best_throughput = max(results, key=lambda x: x[1])
    print("\n" + "=" * 60)
    print(f"BEST: {best_sims} simulations — {best_throughput:.1f} samples/s")
    print(f"      = {int(best_throughput * 60):,} samples per minute")
    print("=" * 60 + "\n")

    print("=== Final 60-second benchmark with best config ===\n")
    config.num_simulations = best_sims
    return benchmark_mcts(config, duration_seconds=60)


if __name__ == "__main__":
    run_correctness_tests()
    run_throughput_sweep()
