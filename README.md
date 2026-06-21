# gpu-kernels

Custom GPU kernels written in [Triton](https://github.com/triton-lang/triton), built progressively from a trivial vector-add up to a fused FlashAttention-style attention kernel. Every kernel is **benchmarked** against its PyTorch / cuBLAS equivalent and **profiled** to explain *why* it's fast or slow.

This repo follows a 12-week roadmap — see [`ROADMAP.md`](./ROADMAP.md).

## Goal

Be able to write and optimize custom GPU kernels — and prove it. The repo walks from a trivial kernel up to a fused attention kernel, where each kernel is:

- written from scratch in Triton,
- benchmarked against the equivalent PyTorch / cuBLAS operation,
- and profiled to show what limits it (memory-bound vs. compute-bound).

## Kernels

| # | Kernel | Status | Notes |
|---|--------|--------|-------|
| 01 | `01_vector_add.py` | ⬜ planned | vs. `torch` add |
| 02 | `02_elementwise_2d.py` | ⬜ planned | 2-D elementwise; `BLOCK_SIZE` sweep |
| 03 | `03_fused_softmax.py` | ⬜ planned | fused softmax, rows in SRAM |
| 04 | `04_fused_rmsnorm.py` | ⬜ planned | **original** fused kernel |
| 05 | `05_matmul.py` | ⬜ planned | tiled, autotuned GEMM |
| 06 | `06_attention_naive.py` | ⬜ planned | unfused attention baseline |
| 07 | `07_flash_attention.py` | ⬜ planned | **capstone**: fused attention |

## Setup

You don't need a local GPU. Development targets **Google Colab free tier (T4)**.

```bash
pip install triton torch
```

Timing uses `triton.testing.do_bench` (correct warmup). Deep profiling uses NVIDIA Nsight Compute (NCU).

## Layout

```
gpu-kernels/
  README.md
  ROADMAP.md
  0*_*.py          # kernels
  benchmarks/      # do_bench scripts + plots
  writeups/        # per-kernel deep dives
```

## Progress log

<!-- One or two sentences per session: what you built, what you measured. -->

- _(nothing yet — starting Week 1)_
