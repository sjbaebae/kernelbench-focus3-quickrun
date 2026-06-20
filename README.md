# kernelbench-focus3-quickrun

Minimal public runner for a reproducible KernelBench `focus3` experiment:

- `1` cheap task: fused `matmul + gelu + softmax`
- `1` mid task: `MLP`
- `1` expensive task: reduced `MinGPT` causal attention
- `1` held-out validation task: reduced `LayerNorm`

This repo is only for environment setup, package bootstrap, prompt files, benchmark definitions, and the launch scripts needed to run the 5-hour router + 3 subagent loop with baseline energy measurement.

## Quickstart

```bash
git clone https://github.com/sjbaebae/kernelbench-focus3-quickrun.git
cd kernelbench-focus3-quickrun
cp .env.example .env
devin auth
bash scripts/bootstrap_quickrun.sh
bash scripts/quickrun_5h_focus3.sh
```

## What It Runs

Train tasks:

- `benchmarks/kernelbench_focus3/train_tasks.jsonl`

Validation task:

- `benchmarks/kernelbench_focus3/val_tasks.jsonl`

Task files:

- `benchmarks/kernelbench_focus3/matmul_gelu_softmax_small.py`
- `benchmarks/kernelbench_focus3/mlp_small.py`
- `benchmarks/kernelbench_focus3/mingpt_causal_attention_small.py`
- `benchmarks/kernelbench_focus3/layernorm_small.py`
- `benchmarks/kernelbench_focus3/baseline_energy_h100.json`

Each task file is also the baseline reference implementation. Other harnesses can consume these baselines directly without using the GEPA runner in this repo.

## Harness Contract

If you want to plug these tasks into another harness, use the task manifests directly:

- `benchmarks/kernelbench_focus3/train_tasks.jsonl`
- `benchmarks/kernelbench_focus3/val_tasks.jsonl`

Each row has:

```json
{"task_id":"...","baseline_path":"...","entry_point":"ModelNew","metadata":{"category":"...","goal":"..."}}
```

Expected candidate contract:

- candidate file must define `class ModelNew(nn.Module)`
- candidate should be source-compatible with the baseline file's `get_inputs()` and `get_init_inputs()`
- scorer compares baseline vs candidate and returns correctness plus baseline/candidate latency and energy

Example direct scorer call for any external harness:

```bash
python scripts/prime_kernelbench_pair.py \
  --baseline benchmarks/kernelbench_focus3/mlp_small.py \
  --candidate /path/to/candidate.py \
  --entry-point ModelNew \
  --num-correct-trials 3 \
  --num-perf-trials 20 \
  --timeout 420
```

## Remote Scoring

The scorer wrapper measures baseline and candidate latency/energy on a remote GPU box through `scripts/prime_kernelbench_pair.py`.

Required `.env` fields:

```bash
PRIME_HOST=ubuntu@your-box
PRIME_SSH_KEY=~/.ssh/your_key
PRIME_REMOTE_ROOT=/home/ubuntu/inferencetimegepa
PRIME_KERNELBENCH_ROOT=/home/ubuntu/KernelBench
```

Optional tracking:

```bash
WANDB_API_KEY=
WANDB_PROJECT=kernelbench-focus3-quickrun
WANDB_RUN_NAME=
```

## Tracking Over Time

Track model performance and energy over time using the run artifacts:

- `runs/<run_id>/iter_*/eval/metrics.jsonl`: per-attempt correctness, reward, baseline latency, candidate latency, baseline energy, candidate energy
- `runs/<run_id>/iter_*/eval/leaderboard.md`: live human-readable summary
- `runs/<run_id>/validation_history.jsonl`: held-out validation summaries across iterations
- W&B, if `WANDB_API_KEY` is set

The energy baseline matters. The scorer records both baseline and candidate joules so you can inspect whether the model is improving absolute candidate energy or just changing latency with no real energy win.

Measured H100 baseline reference values for the three train tasks are checked into:

- `benchmarks/kernelbench_focus3/baseline_energy_h100.json`

## Notes

- `.env`, `runs/`, `wandb/`, `tmp/`, and the local `third_party/KernelBench` clone are ignored.
- `scripts/bootstrap_quickrun.sh` clones KernelBench locally into `third_party/KernelBench` and installs this package.
- `scripts/quickrun_5h_focus3.sh` launches the exact 5-hour run used for the public replication target.
