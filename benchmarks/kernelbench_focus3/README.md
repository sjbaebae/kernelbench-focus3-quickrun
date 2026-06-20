# focus3 Benchmarks

This directory contains the public `focus3` benchmark set:

- `mlp_small.py`: mid-cost task
- `matmul_gelu_softmax_small.py`: cheap fused task
- `mingpt_causal_attention_small.py`: expensive transformer-style task
- `layernorm_small.py`: held-out validation task

Use `train_tasks.jsonl` and `val_tasks.jsonl` as the canonical task manifests.

These files are intentionally small enough to iterate quickly while still preserving:

- one fused operator
- one model block
- one attention-heavy kernel
- one held-out validation baseline
