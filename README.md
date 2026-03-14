# EfficientZero (Chess via pgx)

Implementation of EfficientZero for chess using pgx. This repo includes training, MCTS, and benchmarking utilities.

## Setup
Create or reuse the local virtual environment in `.venv` and install dependencies:

```bash
.venv/bin/pip3 install -r requirements.txt
```

All commands must be run from the repo root (imports assume the root is on `PYTHONPATH`).

## Quick Commands
Run training:
```bash
.venv/bin/python -m scripts.train
```

Run MCTS correctness tests + throughput sweep:
```bash
.venv/bin/python -m utils.test_mcts
```

Smoke-test the chess environment:
```bash
.venv/bin/python -m environments.chess_env
```

## Benchmarks (Repeatable)
MCTS performance benchmark (JSON output, warmup excluded from measurements):
```bash
.venv/bin/python -m utils.bench_mcts_perf --runs 5 --warmup 1 --iterations 200 --num-simulations 50 --out bench_results.json
```

Train-step benchmark:
```bash
.venv/bin/python -m utils.bench_train_step --runs 5 --warmup 1 --iterations 50 --out train_bench_results.json
```

## Profiling
cProfile (CPU):
```bash
.venv/bin/python -m cProfile -o prof_before.prof -m utils.bench_mcts_perf --runs 1 --warmup 0 --iterations 200 --num-simulations 50 --out /tmp/bench_tmp.json
```

Memory (mprof):
```bash
mprof run .venv/bin/python -m utils.bench_mcts_perf --runs 1 --warmup 0 --iterations 200 --num-simulations 50
mprof plot
```

GPU (target machine):
```bash
watch -n 0.5 nvidia-smi
```

## Notes
- Configuration lives in `configs/default_config.py` as class attributes.
- The benchmark harness writes JSON artifacts. Keep them out of version control.
