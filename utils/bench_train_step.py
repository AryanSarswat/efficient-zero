import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

from agents.efficient_zero_agent import EfficientZeroAgent
from configs.default_config import Config
from environments.chess_env import ChessEnvironment
from utils.replay_buffer import GameHistory


def ensure_config_sizes(config: Config) -> None:
    if config.observation_size is None or config.action_size is None:
        env = ChessEnvironment(game_name=config.game_name)
        obs0 = env.reset()
        config.observation_size = int(np.prod(obs0.shape))
        config.action_size = env.action_space_size()


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _make_game(
    rng: np.random.Generator,
    obs_size: int,
    action_size: int,
    length: int,
    uniform_policy: np.ndarray,
) -> GameHistory:
    game = GameHistory()
    for _ in range(length + 1):
        game.observations.append(rng.random(obs_size, dtype=np.float32))
    for _ in range(length):
        game.actions.append(int(rng.integers(action_size)))
        game.rewards.append(float(rng.random()))
        game.policies.append(uniform_policy)
        game.root_values.append(float(rng.random()))
    return game


def _run_once(
    *,
    agent: EfficientZeroAgent,
    iterations: int,
) -> Dict[str, Any]:
    step_times: List[float] = []

    total_start = time.perf_counter()
    for _ in range(iterations):
        step_start = time.perf_counter()
        agent.train_step()
        step_times.append(time.perf_counter() - step_start)
    total_time = time.perf_counter() - total_start

    avg_step = statistics.mean(step_times)
    p50_step = statistics.median(step_times)
    p95_step = statistics.quantiles(step_times, n=20)[18]

    return {
        "iterations": iterations,
        "total_time_s": total_time,
        "steps_per_sec": iterations / total_time,
        "avg_step_ms": avg_step * 1000.0,
        "p50_step_ms": p50_step * 1000.0,
        "p95_step_ms": p95_step * 1000.0,
        "rss_mb": _rss_mb(),
    }


def _summarize(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    keys = [
        "total_time_s",
        "steps_per_sec",
        "avg_step_ms",
        "p50_step_ms",
        "p95_step_ms",
        "rss_mb",
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = [r[key] for r in runs]
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[key] = {"mean": mean_val, "std": std_val}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="EfficientZero train_step benchmark")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--game-length", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--out", type=str, default="train_bench_results.json", help="Output JSON path"
    )
    args = parser.parse_args()

    config = Config()
    ensure_config_sizes(config)

    agent = EfficientZeroAgent(config)
    rng = np.random.default_rng(args.seed)
    uniform_policy = np.ones(config.action_size, dtype=np.float32) / config.action_size

    for _ in range(args.games):
        game = _make_game(
            rng,
            config.observation_size,
            config.action_size,
            args.game_length,
            uniform_policy,
        )
        agent.update(game)

    for _ in range(args.warmup):
        _run_once(agent=agent, iterations=args.iterations)

    runs = []
    for _ in range(args.runs):
        runs.append(_run_once(agent=agent, iterations=args.iterations))

    payload = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "batch_size": config.batch_size,
            "num_unroll_steps": config.num_unroll_steps,
            "runs": args.runs,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "games": args.games,
            "game_length": args.game_length,
        },
        "runs": runs,
        "summary": _summarize(runs),
    }

    out_path = args.out
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote results to {os.path.abspath(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
