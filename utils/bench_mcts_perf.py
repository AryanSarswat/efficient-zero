import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
import gc
from typing import Dict, Any, List

import numpy as np
import torch

from configs.default_config import Config
from environments.chess_env import ChessEnvironment
from models.efficientzero_net import EfficientZeroNet
from utils.mcts import MCTS


def ensure_config_sizes(config: Config) -> None:
    if config.observation_size is None or config.action_size is None:
        env = ChessEnvironment(game_name=config.game_name)
        obs0 = env.reset()
        config.observation_size = int(np.prod(obs0.shape))
        config.action_size = env.action_space_size()


class TimedNet:
    def __init__(self, net: EfficientZeroNet, stats: Dict[str, float]):
        self._net = net
        self._stats = stats

    def eval(self):
        self._net.eval()
        return self

    def initial_inference(self, observation: torch.Tensor):
        start = time.perf_counter()
        out = self._net.initial_inference(observation)
        elapsed = time.perf_counter() - start
        self._stats["init_time_s"] += elapsed
        self._stats["init_calls"] += observation.shape[0]
        self._stats["init_batches"] += 1
        return out

    def recurrent_inference(
        self,
        hidden_state: torch.Tensor,
        action: torch.Tensor,
        reward_context: torch.Tensor,
    ):
        start = time.perf_counter()
        out = self._net.recurrent_inference(hidden_state, action, reward_context)
        elapsed = time.perf_counter() - start
        self._stats["recur_time_s"] += elapsed
        self._stats["recur_calls"] += hidden_state.shape[0]
        self._stats["recur_batches"] += 1
        return out

    def __getattr__(self, name):
        return getattr(self._net, name)


def _rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _run_once(
    *,
    config: Config,
    iterations: int,
    legal_action_count: int,
    seed: int,
) -> Dict[str, Any]:
    stats = {
        "init_time_s": 0.0,
        "init_calls": 0,
        "init_batches": 0,
        "recur_time_s": 0.0,
        "recur_calls": 0,
        "recur_batches": 0,
    }

    net = TimedNet(EfficientZeroNet(config), stats).eval()
    mcts = MCTS(net, config)

    rng = np.random.default_rng(seed)

    iter_times: List[float] = []
    alloc_blocks_start = (
        sys.getallocatedblocks() if hasattr(sys, "getallocatedblocks") else None
    )

    gc_time_s = 0.0
    gc_start = None

    def _gc_cb(phase, info):
        nonlocal gc_time_s, gc_start
        if phase == "start":
            gc_start = time.perf_counter()
        elif phase == "stop" and gc_start is not None:
            gc_time_s += time.perf_counter() - gc_start
            gc_start = None

    gc.callbacks.append(_gc_cb)
    try:
        total_start = time.perf_counter()
        for _ in range(iterations):
            observation = rng.random(config.observation_size, dtype=np.float32)
            legal_actions = rng.choice(
                config.action_size, legal_action_count, replace=False
            ).tolist()
            iter_start = time.perf_counter()
            mcts.run(observation, legal_actions)
            iter_times.append(time.perf_counter() - iter_start)
        total_time = time.perf_counter() - total_start
    finally:
        gc.callbacks.remove(_gc_cb)

    alloc_blocks_end = (
        sys.getallocatedblocks() if hasattr(sys, "getallocatedblocks") else None
    )
    alloc_blocks_per_sec = None
    if alloc_blocks_start is not None and alloc_blocks_end is not None:
        alloc_blocks_per_sec = (alloc_blocks_end - alloc_blocks_start) / total_time

    avg_iter_time = statistics.mean(iter_times)
    p50_iter_time = statistics.median(iter_times)
    p95_iter_time = statistics.quantiles(iter_times, n=20)[18]

    init_avg_ms = (
        (stats["init_time_s"] / max(1, stats["init_calls"])) * 1000.0
    )
    recur_avg_ms = (
        (stats["recur_time_s"] / max(1, stats["recur_calls"])) * 1000.0
    )

    result = {
        "iterations": iterations,
        "total_time_s": total_time,
        "iterations_per_sec": iterations / total_time,
        "simulations_per_sec": (iterations * config.num_simulations) / total_time,
        "avg_iter_ms": avg_iter_time * 1000.0,
        "p50_iter_ms": p50_iter_time * 1000.0,
        "p95_iter_ms": p95_iter_time * 1000.0,
        "avg_init_ms": init_avg_ms,
        "avg_recur_ms": recur_avg_ms,
        "init_calls": stats["init_calls"],
        "recur_calls": stats["recur_calls"],
        "init_batches": stats["init_batches"],
        "recur_batches": stats["recur_batches"],
        "rss_mb": _rss_mb(),
        "gc_time_s": gc_time_s,
        "alloc_blocks_per_sec": alloc_blocks_per_sec,
    }

    if torch.cuda.is_available():
        result["cuda_max_mem_mb"] = (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
        )
    else:
        result["cuda_max_mem_mb"] = None

    return result


def _summarize(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    keys = [
        "total_time_s",
        "iterations_per_sec",
        "simulations_per_sec",
        "avg_iter_ms",
        "p50_iter_ms",
        "p95_iter_ms",
        "avg_init_ms",
        "avg_recur_ms",
        "rss_mb",
        "gc_time_s",
        "alloc_blocks_per_sec",
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for key in keys:
        values = [r[key] for r in runs if r[key] is not None]
        if not values:
            continue
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
        summary[key] = {"mean": mean_val, "std": std_val}
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="MCTS performance benchmark")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--legal-actions", type=int, default=50)
    parser.add_argument("--num-simulations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--out", type=str, default="bench_results.json", help="Output JSON path"
    )
    args = parser.parse_args()

    config = Config()
    ensure_config_sizes(config)
    if args.num_simulations is not None:
        config.num_simulations = args.num_simulations

    base_seed = args.seed

    for i in range(args.warmup):
        _run_once(
            config=config,
            iterations=args.iterations,
            legal_action_count=args.legal_actions,
            seed=base_seed + i,
        )

    runs = []
    for i in range(args.runs):
        runs.append(
            _run_once(
                config=config,
                iterations=args.iterations,
                legal_action_count=args.legal_actions,
                seed=base_seed + args.warmup + i,
            )
        )

    payload = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version,
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "config_num_simulations": config.num_simulations,
            "legal_actions": args.legal_actions,
            "iterations": args.iterations,
            "runs": args.runs,
            "warmup": args.warmup,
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
