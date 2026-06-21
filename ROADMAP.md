# GPU Kernel Engineering — A 12-Week Roadmap

*From backend SWE to interview-ready. ~1 hour/day. Python-first (Triton), with CUDA fundamentals underneath.*

---

## 1. The main goal (read this first)

By the end of this plan you will be able to **write and optimize custom GPU kernels** — the small, parallel functions that do the actual math inside AI models and scientific code — and prove it with a public GitHub repo.

Concretely, "done" means a repository that walks from a trivial kernel up to a **fused FlashAttention-style attention kernel**, where each kernel is:

- written by you in **Triton** (a Python language for GPU kernels),
- **benchmarked** against the equivalent PyTorch / cuBLAS operation,
- and **profiled** to show *why* it's fast or slow.

That repo is the thing you put on your resume and walk an interviewer through. It targets the **GPU kernel engineer / ML performance engineer** lane — the highest-paying, most reachable pivot from backend software.

You are **not** trying to become a chip designer or learn RTL. You are becoming the person who takes a slow or expensive operation and rewrites it to run near the hardware's limit.

---

## 2. What to learn first — the conceptual spine

These are the six ideas everything else hangs on. Learn them **in this order**; each week below reinforces one or more.

1. **Host vs. device, and what a "kernel" is.** Your CPU (host) launches a function (the kernel) that runs in parallel across thousands of GPU (device) threads. Everything starts here.
2. **The execution hierarchy.** In CUDA: a *grid* of *blocks* of *threads*. In Triton you work one level up: a *program* operates on a *tile* (a chunk of an array) and Triton maps it to threads for you. Knowing both lets you read CUDA and write Triton.
3. **The memory hierarchy.** Global memory (DRAM/HBM — large but slow) → shared memory (SRAM — tiny but fast) → registers. **The whole game is moving data less.** This is the single most important performance idea.
4. **Profiling and the roofline.** Before optimizing anything, measure it. Is the kernel *memory-bound* (waiting on data) or *compute-bound* (waiting on math)? You optimize the two completely differently.
5. **The two big levers: fusion and tiling.** *Fusion* = do more work per trip to slow memory. *Tiling* = load a chunk into fast memory and reuse it many times. Almost every optimization is one of these.
6. **The canonical kernels.** Reduction/softmax → matrix multiply (GEMM) → fused attention. Master these three and you've covered ~80% of what AI kernels are.

---

## 3. Your toolkit (equipment & setup)

You do **not** need to buy a GPU.

| Need | Use |
|---|---|
| A GPU | **Google Colab free tier** (Tesla T4). Set runtime → T4 GPU. Runs CUDA and Triton fine. Kaggle is a backup (free GPU hours). |
| Language | **Python.** `pip install triton torch`. No C++ required to start. |
| Baselines | **PyTorch** — every kernel gets compared to its `torch` equivalent. |
| Timing | `triton.testing.do_bench` (handles warmup correctly — don't hand-time). |
| Deep profiling | **NVIDIA Nsight Compute (NCU)** — introduced in Week 3. |
| Your work | One **GitHub repo** (suggested name: `gpu-kernels`). Every kernel + benchmark lands here. |

**Note on cuTile:** NVIDIA's newer tile language needs an Ampere/Ada-or-newer GPU and a recent driver, so the free Colab T4 won't run it. Learn Triton first — the tile mental model is identical, so cuTile is a short hop later when you rent a cloud A100/L4 (~$1/hr on RunPod, Lightning, or vast.ai).

**Day-0 checklist (do before Week 1):**
- [ ] Open Colab, set runtime to T4 GPU, run `!nvidia-smi` (confirm a GPU appears).
- [ ] `!pip install triton` and `import triton` succeeds.
- [ ] Create the GitHub repo with a README stub.

---

## 4. Glossary (anchors for the new vocabulary)

- **Kernel** — a function that runs in parallel on the GPU.
- **Thread / block / grid** — the CUDA hierarchy of parallel work units.
- **Warp** — a group of 32 threads executed in lockstep (the real unit of GPU scheduling).
- **SM (Streaming Multiprocessor)** — a GPU's core compute unit; a GPU has many.
- **Global memory (DRAM / HBM)** — large, slow, off-chip memory.
- **Shared memory (SRAM)** — small, fast, on-chip memory shared within a block.
- **Coalescing** — having neighboring threads read neighboring memory addresses, so one wide memory transaction serves many threads. Uncoalesced access is a top cause of slow kernels.
- **Occupancy** — how fully the GPU's thread slots are used; too low wastes the machine.
- **Tiling** — loading a block of data into fast memory and reusing it many times before discarding it.
- **Fusion** — combining several operations into one kernel to avoid extra round-trips to slow memory.
- **GEMM** — General Matrix-Matrix Multiply; the core operation of deep learning.
- **Tensor Cores** — specialized hardware units that do small matrix multiplies extremely fast (used via `tl.dot` in Triton).
- **Memory-bound vs. compute-bound** — limited by data movement vs. by arithmetic. The roofline model tells you which.
- **Roofline model** — a simple plot that predicts whether a kernel is limited by memory bandwidth or compute, based on its *arithmetic intensity* (math per byte moved).

---

## 5. The resources (your "class" + your "GitHub")

**The class — GPU MODE (formerly CUDA MODE).** A free lecture series + reading group run by Mark Saroufim (PyTorch/Meta) and Andreas Köpf. Beginner-friendly, profiling-first.
- Lectures on YouTube; companion code at the `gpu-mode/lectures` GitHub repo.
- Excellent written notes by Christian Mills (search "Christian Mills GPU MODE notes") — use these to review without re-watching.

**The textbook — PMPP.** *Programming Massively Parallel Processors* by Hwu, Kirk & El Hajj (4th edition, 2023). The standard CUDA text; GPU MODE follows it. Read the chapters listed each week — you don't need to read it cover to cover.

**The GitHub to follow — the official Triton tutorials.** In the `triton-lang/triton` repo under `python/tutorials`. A deliberate progression: `01-vector-add` → `02-fused-softmax` → `03-matrix-multiplication` → `06-fused-attention`.

**Supporting repos (optional, for extra practice):**
- `rkinas/triton-resources` — curated list + daily challenges.
- `VikParuchuri/triton_tutorial` — beginner-oriented walk-through.
- For a CUDA-C++ taste later: NVIDIA's "An Even Easier Introduction to CUDA" Colab notebook.

---

## 6. How to run each session (~1 hour)

A repeatable pattern keeps the hour productive:

- **~20 min — Learn.** Watch the lecture segment or read the PMPP pages for the week.
- **~30 min — Build.** Type the kernel yourself (don't copy-paste). Make it run on Colab.
- **~10 min — Measure & note.** Benchmark vs. PyTorch, write one or two sentences in the repo README about what you saw.

Two rules: **depth over speed** (the GEMM and attention weeks are genuinely hard and may take longer — that's expected, not failure), and **everything goes in the repo** (a kernel you didn't commit didn't happen).

---

## 7. The 12-week plan

### Phase 1 — Foundations (Weeks 1–3)

**Week 1 — How a GPU runs your code**
- Watch: GPU MODE Lecture 1 (why kernels matter) + Lecture 3 (CUDA for Python programmers — uses free Colab).
- Read: PMPP Ch. 1–2.
- Build: Triton tutorial `01-vector-add`. Benchmark vs. `torch` addition.
- Learn first: host vs. device, what a kernel is, the program/tile idea, launching a grid.
- **Done:** `01_vector_add.py` runs on Colab and matches torch, with a printed timing comparison.

**Week 2 — Threads, blocks, and the memory hierarchy**
- Watch: GPU MODE Lecture 2 (PMPP Ch. 1–3 walkthrough).
- Read: PMPP Ch. 3 (mapping threads to multi-dimensional data).
- Build: extend to a 2-D elementwise kernel (e.g., RGB→grayscale or a masked add). Vary `BLOCK_SIZE` and watch timing change.
- Learn first: global vs. shared memory vs. registers; why coalescing matters.
- **Done:** `02_elementwise_2d.py` + a README note on what `BLOCK_SIZE` did to performance.

**Week 3 — Profiling: find the bottleneck before you optimize**
- Watch: GPU MODE Lecture 8 (performance checklist: coalescing, occupancy, divergence, tiling).
- Read: PMPP Ch. 5 (skim; focus on coalescing & occupancy).
- Build: a `benchmarks/` script using `triton.testing.do_bench` (with warmup). Install/open Nsight Compute and read one report.
- Learn first: memory-bound vs. compute-bound, the roofline, arithmetic intensity, occupancy.
- **Done:** every kernel so far is benchmarked with proper warmup; README classifies each as memory- or compute-bound.

### Phase 2 — Fusion & reductions (Weeks 4–5)

**Week 4 — Reductions & fused softmax**
- Watch: GPU MODE Lecture 9 (parallel reductions).
- Read: PMPP reduction chapter (Ch. 10 in the 4th ed.).
- Build: Triton tutorial `02-fused-softmax`. The lesson: keep each row in SRAM and fuse the whole softmax into one kernel.
- Learn first: reduction patterns, operator fusion, keeping data on-chip.
- **Done:** `03_fused_softmax.py` beats `torch.softmax` on wide rows; README explains the fusion win.

**Week 5 — Your first original kernel (fusion in practice)**
- Review: GPU MODE Lecture 4 (memory management, kernel fusion, tiling).
- Build: design your **own** fused kernel — a fused **RMSNorm** (or fused dropout+activation). Not from a tutorial. Benchmark vs. the unfused torch sequence.
- Learn first: kernel-launch overhead, intermediate tensors, fusion as the core lever.
- **Done:** `04_fused_rmsnorm.py` (your design), benchmarked. **This is your first resume-worthy, original kernel.**

### Phase 3 — Matrix multiply / GEMM (Weeks 6–8)

**Week 6 — Tiled GEMM, part 1**
- Read: PMPP Ch. 4–5 (tiled matrix multiplication — *the* canonical tiling chapter).
- Watch: GPU MODE matmul lecture.
- Build: start Triton tutorial `03-matrix-multiplication`. Get a correct tiled GEMM (validate vs. `torch.matmul`).
- Learn first: tiling for data reuse, why naive matmul is memory-bound, 2-D program→tile mapping.
- **Done:** `05_matmul.py` — correct tiled GEMM.

**Week 7 — GEMM part 2: autotuning & tensor cores**
- Build: finish the matmul tutorial — add `@triton.autotune` over block sizes / `num_stages` / `num_warps`; make sure `tl.dot` hits tensor cores (dimensions multiples of 16). Benchmark vs. cuBLAS (`torch.matmul`).
- Learn first: autotuning, pipelining (`num_stages`), `num_warps`, tensor cores, "% of cuBLAS."
- **Done:** GEMM reaching a meaningful fraction of cuBLAS throughput; README has a GFLOP/s-vs-size plot. **Strong portfolio piece.**

**Week 8 — Consolidate & profile the GEMM**
- Build: profile the matmul in Nsight Compute, find the limiter, try one improvement (block size, vectorized loads). Write up the journey.
- Learn first: reading an NCU report; occupancy vs. memory-throughput tradeoffs.
- **Done:** a short repo writeup *"Optimizing a Triton GEMM"* with before/after numbers (doubles as a blog post / interview story).

### Phase 4 — Fused attention capstone (Weeks 9–11)

**Week 9 — Attention math + the FlashAttention idea**
- Read/Watch: a FlashAttention explainer (GPU MODE has one). Understand: tiling + **online softmax** avoids ever materializing the full N×N score matrix.
- Build: a **naive** (unfused) attention in Triton — QKᵀ, softmax, ·V — to feel the memory problem.
- Learn first: the attention computation, why the N×N matrix is the bottleneck, streaming softmax.
- **Done:** `06_attention_naive.py` correct vs. a torch reference.

**Week 10 — FlashAttention capstone, part 1**
- Build: work through Triton tutorial `06-fused-attention`. Fuses QKᵀ + softmax + ·V into one kernel with tiling + online softmax. **Expect this to be hard — that's the point.**
- Learn first: the online-softmax recurrence (running max/sum), tiling over the sequence dimension.
- **Done:** `07_flash_attention.py` matches `torch.nn.functional.scaled_dot_product_attention`.

**Week 11 — FlashAttention capstone, part 2: benchmark + profile**
- Build: benchmark fused vs. naive vs. torch SDPA across sequence lengths; profile; document the memory savings.
- **Done:** latency/memory-vs-sequence-length plots + writeup *"Building a fused attention kernel."*

### Phase 5 — Polish & portfolio (Week 12)

**Week 12 — Ship it**
- Build: clean the repo; write the top-level README (kernel list + benchmark plots); one writeup per major kernel; finalize the resume bullet.
- Stretch: enter a GPU MODE kernel challenge, or open a small PR to a Triton kernel library (e.g., FlagGems).
- **Done:** a public repo that tells a story from vector-add to FlashAttention, with numbers. Resume updated.

---

## 8. The capstone repo (your resume centerpiece)

Suggested structure:

```
gpu-kernels/
  README.md                  # overview + benchmark plots + what you learned
  01_vector_add.py
  02_elementwise_2d.py
  03_fused_softmax.py
  04_fused_rmsnorm.py         # your original kernel
  05_matmul.py                # tiled, autotuned GEMM
  06_attention_naive.py
  07_flash_attention.py       # the capstone
  benchmarks/                 # do_bench scripts + plots
  writeups/
    optimizing-a-triton-gemm.md
    building-a-fused-attention-kernel.md
```

What makes it interview-credible: a **clear progression**, **numbers** (speedup vs. PyTorch, % of cuBLAS), and **writeups that explain *why*** — that's what separates "did a tutorial" from "understands performance."

---

## 9. Resume-ready writeup

**Project line:**

> **GPU Kernel Optimization** — *personal project* · github.com/<you>/gpu-kernels

**Bullets (adapt the numbers to your real results):**

- Implemented and optimized a progression of custom GPU kernels in **Triton** (vector ops, fused softmax, fused RMSNorm, tiled **GEMM**, and a fused **FlashAttention**-style attention kernel).
- Achieved up to **N×** speedups over native PyTorch and reached **X%** of cuBLAS throughput on FP16 matrix multiply by applying **tiling, operator fusion, autotuning, and tensor-core** utilization.
- Profiled kernels with **NVIDIA Nsight Compute** to diagnose memory-bandwidth and occupancy bottlenecks; documented each optimization with reproducible benchmarks.

**Skills keywords (for the skills section / ATS):**
GPU programming · CUDA · Triton · kernel optimization · memory coalescing · shared-memory tiling · operator fusion · GEMM · FlashAttention · roofline analysis · Nsight Compute profiling · PyTorch

**Interview talking points — be ready to explain:**
- memory-bound vs. compute-bound, and how you told which a kernel was;
- why operator fusion reduces memory traffic;
- how tiling enables data reuse in your GEMM;
- the online-softmax trick that lets FlashAttention skip the N×N matrix;
- exactly how you measured and validated each speedup.

---

## 10. After the 12 weeks (next hops)

- **Contribute upstream:** a kernel or fix to Triton, FlagGems, vLLM, or SGLang — real open-source signal.
- **Try cuTile:** rent a cloud Ampere/Ada GPU and port one of your kernels to NVIDIA's tile model; the concepts carry straight over.
- **Go down a layer:** learn CUDA C++ properly (finish PMPP) so you understand what Triton compiles to — needed for some roles.
- **Compete:** GPU MODE kernel leaderboards/challenges are a great forcing function and a talking point.
- **Apply:** GPU kernel engineer, ML performance engineer, and CUDA/compute software roles — several explicitly value open-source kernel work, which you'll now have.

---

*Depth over speed. One hour a day. Commit everything. The repo is the résumé.*
