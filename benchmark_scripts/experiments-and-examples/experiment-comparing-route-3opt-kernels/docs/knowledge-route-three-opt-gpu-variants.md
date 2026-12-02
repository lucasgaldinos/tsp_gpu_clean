---
title: "Intra-Route 3-Opt GPU Variants for VRP: Segmented Block (S), Warp per Route (C) and Warp/Block Hybrid (C-hybrid)"
description: >
  Self-contained experiment on the intra-route (VRP) 3-opt CUDA kernels. Documents the frozen
  copy of the kernels and headers taken from `src/` on 2026-12-02, the diagnosis of the
  first-cut-only thread distribution, the three designs S, C and C-hybrid, the measured table on a
  GTX 1050 (compute capability 6.1, 5 SMs), and why the warp-versus-block threshold must be measured per GPU.
created: 2026-12-02
status: final
author:
  - "Lucas Galdino"
  - "Claude Sonnet 5.5"
type: analysis
scope: local
modifications:
  - date_modified: 2026-12-02
    modifications:
      - description: >
          Created from section 5 of `experiment-comparing-3opt-and-2opt/docs/knowledge-three-opt-gpu-local-search.md`
          when the intra-route variants moved into their own experiment. The measured numbers are copied
          verbatim; the kernels now include only the frozen headers of this folder.
related_files:
  - "[gpu_route_three_opt_variants.py](../gpu_route_three_opt_variants.py)"
  - "[measure_route_three_opt_variants.py](../measure_route_three_opt_variants.py)"
  - "[test_gpu_route_three_opt_variants.py](../test_gpu_route_three_opt_variants.py)"
  - "[algorithms.json](../configs/algorithms.json)"
  - "[three_opt_route_gpu.py](../../../../src/algorithms/strategies/local_search/three_opt_route_gpu.py)"
  - "[intra_route_three_opt.cuh](../kernels/intra_route_three_opt.cuh)"
  - "[three_opt_route_warp_per_route.cu](../kernels/three_opt_route_warp_per_route.cu)"
  - "[table-of-symbols.plan.md](../../../../documents_tcc/plan/table-of-symbols.plan.md)"
tags:
  - algorithm/three-opt
  - algorithm/vrp
  - algorithm/cuda-kernels
  - benchmark/gpu
  - benchmark/reproducibility
  - analysis/architecture
  - analysis/performance
  - guide/cuda
  - notes/hardware
---

# Intra-Route 3-Opt GPU Variants for VRP

## 1. Frozen copy and provenance

Everything this experiment compiles lives under [kernels/](../kernels/intra_route_three_opt.cuh). The three entry points (`three_opt_route_segmented_block.cu`, `three_opt_route_warp_per_route.cu`, `three_opt_route_warp_block_hybrid.cu`) and the eight headers they reach (`intra_route_three_opt.cuh`, `three_opt_route_triple_space.cuh`, `three_opt_common.cuh`, `two_opt_common.cuh`, `directed_flip_prefix.cuh`, `vrp_route_prefix_buffers.cuh`, `block_reductions.cuh`, `pairwise_device.cuh`) are a **frozen copy taken from `src/` on 2026-12-02**, byte for byte. The headers keep the names they have in `src/`; they cannot shadow the `src/` ones because [gpu_route_three_opt_variants.py::_compile_variant](../gpu_route_three_opt_variants.py) passes this folder as the only `-I` directory, so a `src/` build never sees them and this experiment never sees `src/` headers. The `three_opt_common.cuh` here is the route-capable header, not the older tour copy that `experiment-comparing-3opt-and-2opt` freezes under the same name.

The Python side still imports `LocalSearchGPURouteThreeOpt` from `src/` (decoding of Giant-Tour inputs, distance operands, penalties, device workspace). The workspace layout is defined by `route_table_make` in the frozen header and by the `src/` class: if `src/` changes that layout, this experiment must be re-frozen together with the class, or it will keep running the old kernel against a new workspace.

> [!NOTE]
> Hardware of every number below: NVIDIA GeForce GTX 1050 (Pascal, GP107), compute capability 6.1, 5 streaming multiprocessors, 48 KB of shared memory per block. The `n = 100` cells fill fewer than 5 SMs' worth of resident blocks, so they say little about larger GPUs.

## 2. Diagnosis

The 3-opt that refines each depot-delimited route of a VRP individual ([three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt](../../../../src/algorithms/strategies/local_search/three_opt_route_gpu.py)) has a different work shape from the tour kernels. A route with $m$ customers has $\Theta(m^3)$ cut triples, and the routes of one individual are independent of each other. The design question is how to map those independent triple spaces onto threads.

The earlier intra-route kernel, [three_opt_common.cuh::three_opt_scan_neighborhood](../kernels/three_opt_common.cuh), distributed only the first cut $i$ over the threads of a block. A route with $m$ customers therefore kept at most $m-1$ threads busy, and the remaining threads only waited at the block barriers and reductions. The scaling was inverted: at $n = 600$ and $m = 10$, 128 threads took 93.65 ms against 43.01 ms for 32 threads, a 2.2× slowdown (GTX 1050, population 100, 10 passes).

## 3. The three designs

| Variant | Unit of work | Parallel axis | Experiment kernel |
| --- | --- | --- | --- |
| S (segmented block) | one block per individual | linear space of the triples of all routes, with a segmented reduction per route | `kernels/three_opt_route_segmented_block.cu` |
| C (warp per route) | one warp per route, routes taken from a block-level queue | the warp splits the route's cut triples over its 32 lanes | `kernels/three_opt_route_warp_per_route.cu` |
| C-hybrid-$\tau$ | as C; routes with more than $\tau$ customers go to the whole block | warp up to $\tau$, block above $\tau$ | `kernels/three_opt_route_warp_block_hybrid.cu` |

A first-order model separates the two granularities. Let $c$ be the cost of evaluating one cut triple, $B$ the block size and $\tau_{\text{sync}}$ the cost of the block barriers and reduction. Then

$$
t_{\text{warp}}(m) \approx \frac{c\,m^3}{32}, \qquad
t_{\text{block}}(m) \approx \frac{c\,m^3}{B} + \tau_{\text{sync}},
$$

and the block wins only when $c\,m^3\left(\tfrac{1}{32} - \tfrac{1}{B}\right) > \tau_{\text{sync}}$. This is a model, not a measurement. It ignores the SM: a warp-per-route kernel keeps many routes in flight at once, so the crossover moves with the number of SMs, the resident warps and the memory latency.

## 4. Measured results

The table gives the time in milliseconds for each cell, from the measurement session's JSON (`f2_variants.json`, not versioned). The columns are the variants; `C-hybrid-32/64/128` are the thresholds $\tau$ in customers.

| regime | n | threads per block | S | C | C-hybrid-32 | C-hybrid-64 | C-hybrid-128 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | 100 | 32 | 4.79 | 1.58 | 2.67 | 2.66 | 2.66 |
| uniform | 100 | 128 | 4.06 | 1.57 | 2.17 | 2.18 | 2.16 |
| uniform | 1000 | 32 | 124.05 | 15.89 | 23.98 | 23.98 | 24.00 |
| uniform | 1000 | 128 | 102.54 | 15.53 | 17.14 | 17.15 | 17.15 |
| uniform | 2000 | 32 | 311.62 | 35.21 | 50.93 | 50.91 | 50.84 |
| uniform | 2000 | 128 | 276.31 | 35.32 | 36.81 | 36.80 | 36.78 |
| random-cut | 100 | 32 | 85.83 | 35.57 | 73.79 | 37.46 | 37.48 |
| random-cut | 100 | 128 | 50.75 | 38.84 | 43.72 | 41.15 | 41.28 |
| random-cut | 1000 | 32 | 1365.58 | 395.41 | 802.87 | 472.35 | 394.01 |
| random-cut | 1000 | 128 | 893.84 | 340.69 | 507.64 | 341.94 | 341.70 |
| random-cut | 2000 | 32 | 3072.06 | 1056.69 | 2019.45 | 1115.89 | 936.47 |
| random-cut | 2000 | 128 | 2270.81 | 898.58 | 1538.68 | 900.17 | 795.38 |

- **Same answer, different speed.** Each cell ran the five variants on the same instance, and all of them return the same `cost_in` and `cost_out` (60 runs, 12 cells).
- **Pure C is the fastest in 9 of 12 cells.** C-hybrid-128 wins in three cells, all with random-cut routes (up to 68 customers): $n = 1000$ at 32 threads (394.01 against 395.41 ms, a 0.4% margin), $n = 2000$ at 32 threads (936.47 against 1056.69 ms) and $n = 2000$ at 128 threads (795.38 against 898.58 ms).
- **Hybrid with $\tau = 32$ is slower than pure C in all 12 cells** (1.04× to 2.07×). The design note attributes this to the two-stage election of the hybrid, which rescans the candidate moves. A profile that isolates that rescan was not run.
- **S is slower than C by 1.31× to 8.85×.** The largest gaps appear on uniform routes.
- **The `src/` route class agrees with the experiment.** Timings of the `src/` C kernel and of its C-hybrid-32 build match the experiment's ones in 24 cells (median difference 0.4%, maximum 12.5%).

## 5. Why the hardware matters

The warp-versus-block crossover depends on the SM count, the number of resident warps and the memory latency. All three change between GPUs. A threshold measured here, on five SMs, does not transfer to a GPU with more SMs. That is why the `src/` class defaults to `hybrid_threshold=None` (pure warp) and accepts an integer only as an explicit, measured choice (see `DP18-15` in [table-of-symbols.plan.md](../../../../documents_tcc/plan/table-of-symbols.plan.md)). Re-running [measure_route_three_opt_variants.py](../measure_route_three_opt_variants.py) on the target GPU is the only way to place the threshold.

Literature placement:

- O'Neil & Burtscher (2015) assign each thread one or more iterations of the outer $i$-loop. That mapping is designed for $n \ge \text{blockDim}$, so a route of 10 customers cannot fill a block under it ([oneil2015rethinking](../../../../documents_tcc/tex/thesis/refs.bib)).
- Skinderowicz (2020, *Future Generation Computer Systems* 106, 277–295) lets a warp group of 32 threads search the 2-opt pair cooperatively. That is the granularity of variant C.
- Abdelatti & Sodhi (2020, GECCO '20) use one thread per route in their code ([abdelatti2020improvedgpuheuristic](../../../../documents_tcc/tex/thesis/refs.bib)). That is the unit of work of C with one lane instead of a warp.
- Lei, Hao & Wu (2025, arXiv:2506.17357) report speedups of up to about 2× for intra-route operators at 1000 nodes.

## 6. Executable anchor

```python
from algorithms.strategies.local_search.three_opt_route_gpu import LocalSearchGPURouteThreeOpt

pure = LocalSearchGPURouteThreeOpt(hybrid_threshold=None)  # one warp per route (variant C)
print("threshold:", pure.hybrid_threshold)
try:
    LocalSearchGPURouteThreeOpt(hybrid_threshold=0)
except ValueError as exc:
    print("ValueError:", exc)
```

Run from the repository root with `PYTHONPATH=src`. Observed output on 2026-12-02:

```text
threshold: None
ValueError: hybrid_threshold must be None or an integer in [1, 2147483646], got 0
```

## References

- **O'Neil, M. A., & Burtscher, M.** (2015). *Rethinking the Parallelization of Random-Restart Hill Climbing: A Case Study in Optimizing a 2-Opt TSP Solver for GPU Execution*. GPGPU-8, pp. 99–108.
- **Skinderowicz, R.** (2020). *The GPU-based parallel Ant Colony System*. Future Generation Computer Systems, 106, 277–295.
- **Abdelatti, M., & Sodhi, M.** (2020). *An improved GPU-accelerated heuristic technique applied to the capacitated vehicle routing problem*. GECCO '20.
- **Lei, Hao & Wu** (2025). arXiv:2506.17357.
