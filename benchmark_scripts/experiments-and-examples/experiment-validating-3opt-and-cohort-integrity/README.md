---
title: Validation of the 3-opt operators and of the cohort integrity checks
description: >
  Protocol and observed results of four short validation scripts that collect the missing definition-of-done
  evidence of Tasks 18.6, 18.7, 18.8 and 18.13 on small instances: the accelerated-code gates of
  `LocalSearchGPURouteThreeOpt`, the directed-versus-symmetric 3-opt time ratio, the twin checkpoint and
  statistics paths of a `TSP` instance and its `CVRP` twin, and the unpaired-cohort flag with byte parity of
  `tsp-report`. Each script runs in well under two minutes on a GTX 1050.
created: 2026-12-02
status: final
author:
  - "Lucas Galdino"
  - "Claude Sonnet 5.5"
type: guide
scope: local
modifications:
  - date_modified: 2026-12-02
    modifications:
      - description: >
          Created the experiment: four scripts (one per task), their protocol and the numbers observed on the
          validation machine.
related_files:
  - "[SKILL.md](../../../.agents/skills/code-review-and-quality/SKILL.md)"
  - "[gpu-and-scientific-computing-review.md](../../../.agents/skills/code-review-and-quality/references/gpu-and-scientific-computing-review.md)"
  - "[three_opt_route_gpu.py](../../../src/algorithms/strategies/local_search/three_opt_route_gpu.py)"
  - "[three_opt_gpu.py](../../../src/algorithms/strategies/local_search/three_opt_gpu.py)"
  - "[checkpoint_io.py](../../../src/benchmarking/runner/checkpoint_io.py)"
  - "[cohort.py](../../../src/benchmarking/analysis/cohort.py)"
  - "[report.py](../../../src/cli/report.py)"
tags:
  - guide/experiments
  - benchmark/reproducibility
  - benchmark/gpu
  - algorithm/three-opt
  - algorithm/vrp
  - review/gpu-gates
  - analysis/performance
  - notes/hardware
---

# Validation of the 3-opt operators and of the cohort integrity checks

Every script writes only under [results/](./results) of this folder and takes its inputs from the repository. The
chapter 4 checkpoints (`benchmark_scripts/experiments-and-examples/chapter4/results/checkpoints`) are a read-only input:
the `results/` folder of the repository root does not exist on the validation machine, so that corpus is the parity
corpus of Task 18.7. Run from the repository root:

```bash
for s in validate_route_three_opt_gates validate_directed_three_opt_time_ratio \
         validate_checkpoint_twin_paths validate_cohort_unpaired_flag; do
  .venv/bin/python benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity/$s.py
done
.venv/bin/python -m pytest benchmark_scripts/experiments-and-examples/experiment-validating-3opt-and-cohort-integrity -q
```

Hardware of every timing: NVIDIA GeForce GTX 1050 (Pascal GP107), compute capability 6.1, 5 SMs.

## Baseline

The cohort tasks need a "before". The baseline is the pinned commit `2c756e3`, the last one before the Phase 18 fixes
under validation: [validation_common.py::export_baseline_src](./validation_common.py) extracts its `src/` with
`git archive` into a temporary directory, and the same command runs against it and against the current tree. The commit
is pinned rather than `HEAD` because, once the fixes are committed, `HEAD` carries them and a rerun would compare the
tree with itself. The repository is never modified.

## Task 18.6: accelerated-code gates for `LocalSearchGPURouteThreeOpt`

Script: [validate_route_three_opt_gates.py](./validate_route_three_opt_gates.py). Instance: seeded random `CVRP`,
100 customers, depot at the centre, unit demands, resident batch of 64 rows with uniform routes of 10 customers,
`max_iterations=10`, `threads_per_block=128`. Evidence goes to `results/route_three_opt_gates.json`.

| Gate | Protocol | Observed |
| --- | --- | --- |
| 1, decorator sync | `improve_batch.__wrapped__` against the decorated `improve_batch`, 20 calls per round, 3 rounds alternating the order, on a resident batch; enqueue time per call | raw 0.074 ms, decorated 0.074 ms, ratio 1.00 (an earlier run gave 1.08); synchronised 1.384 ms against 1.382 ms per call. The decorator does not block. |
| 5, kernel structure | source analysis of `three_opt_route_steepest.cu` and its include closure ([validate_route_three_opt_gates.py::audit_kernel_structure](./validate_route_three_opt_gates.py)) | grid guard `if (ind_idx >= batch_size) { return; }` in `three_opt_route_steepest.cu::three_opt_route_steepest_kernel`; `__syncthreads` reachable from `warp_route_queue`: none (20 reachable functions listed in the JSON); every `tid == 0` / `lane == 0` block is a single statement (`intra_route_three_opt.cuh::route_segmented_passes`, `intra_route_three_opt.cuh::intra_route_three_opt_row`, `intra_route_three_opt.cuh::warp_route_queue`, `three_opt_common.cuh::three_opt_elect_best`, `directed_flip_prefix.cuh::directed_flip_prefix_build`, `block_reductions.cuh::block_reduce_sum`, `block_reductions.cuh::block_reduce_argmin_double_int`): no serial loop. |
| 7, `warmup()` purity | snapshot of `context.rng.bit_generator.state`, the strategy RNG state, h2d / d2h / launch / call counters and `context.h2d_bytes` before and after `warmup()`; the bare `_warmup_impl` on a twin instance as the observation that fails without the guard | identical after `warmup()`; the bare `_warmup_impl` changes `strategy_call_count`, `strategy_kernel_launches` and `strategy_total_elapsed_ms`. |
| 8, lanes and size | triples $\binom{m+1}{3}$ over 32 lanes; newline count (`wc -l`) of the operator's modules | see below |

Lane utilisation of one warp on a route of $m$ customers is $\binom{m+1}{3} \big/ \left(32 \lceil \binom{m+1}{3} / 32 \rceil\right)$:

| $m$ | 2 | 3 | 5 | 10 | 20 | 34 | 68 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| triples | 1 | 4 | 20 | 165 | 1330 | 6545 | 52394 |
| lane utilisation | 0.031 | 0.125 | 0.625 | 0.859 | 0.990 | 0.998 | 1.000 |
| busy threads of 128, first-cut-only kernel | 1 | 2 | 4 | 9 | 19 | 33 | 67 |

`wc -l`: `three_opt_route_gpu.py` 315, `three_opt_route_steepest.cu` 63, `three_opt_route_triple_space.cuh` 270,
`vrp_route_prefix_buffers.cuh` 352, `three_opt_common.cuh` 616, `intra_route_three_opt.cuh` 786.

> [!WARNING]
> Two modules exceed the ~600 line ceiling of gate 8: `intra_route_three_opt.cuh` (786) and `three_opt_common.cuh`
> (616). The script reports them; whether their cohesion justifies the size is a review decision, not a script verdict.

## Task 18.13: directed against symmetric 3-opt

Script: [validate_directed_three_opt_time_ratio.py](./validate_directed_three_opt_time_ratio.py). One fixed instance:
seeded random `EUC_2D` `TSP` with `n = 100` (seed 7), exhaustive scans on both sides (`candidate_k=None`), median of 3
timed calls after one untimed call.

| Pair | Population | Passes | Symmetric | Directed | Ratio | Outputs equal |
| --- | --- | --- | --- | --- | --- | --- |
| GPU, `batch` mode (`LocalSearchGPUTourThreeOpt` / `...Asymmetric`) | 64 | 10 | 177.85 ms | 260.41 ms | 1.464 | yes |
| CPU, `best` mode (`LocalSearchCPUTourThreeOpt` / `...Asymmetric`) | 2 | 3 | 1334.90 ms | 1725.62 ms | 1.293 | yes |

On a symmetric matrix the flip prefix $G$ is zero, so the directed class must return the symmetric tours; the equality
column is that check. The CPU population and pass count are smaller because the exhaustive CPU scan is $O(n^3)$ per pass.

## Task 18.8: twin checkpoint and statistics paths

Script: [validate_checkpoint_twin_paths.py](./validate_checkpoint_twin_paths.py). The twin is `eil51` as `TSP` (the
chapter 4 checkpoints `CPU` and `FullGPUModular`) and as `CVRP` (the same payload relabelled).

| Code | `TSP` checkpoint / stats | `CVRP` checkpoint / stats |
| --- | --- | --- |
| baseline `2c756e3` | `eil51_CPU.json` / `eil51_stats.json` | `eil51_CPU.json` / `eil51_stats.json` (the same files: collision; after writing both only `eil51_CPU.json` exists and its `problem_type` is `CVRP`) |
| working tree | `eil51_CPU.json` / `eil51_stats.json` | `eil51_CVRP_CPU.json` / `eil51_CVRP_stats.json` |

`tsp-report` on the four working-tree checkpoints exits `0` and writes `eil51_stats.json` and `eil51_CVRP_stats.json`.

## Task 18.7: unpaired cohort and byte parity

Script: [validate_cohort_unpaired_flag.py](./validate_cohort_unpaired_flag.py).

**Flag.** Two `eil51` checkpoints whose `raw_seeds` differ (42.. against 1042..):

| Run | Exit code | Files written | First message |
| --- | --- | --- | --- |
| baseline `2c756e3` | 0 | 4 | none: the divergence is not detected |
| working tree, no flag | 2 | 0 | `ERROR: Cohort is not comparable:` (the divergent checkpoints are listed) |
| working tree, `--allow-unpaired-cohort` | 0 | 4 | `WARNING: --allow-unpaired-cohort in effect: problem 'eil51': raw_seeds differ over the common prefix of 30 run(s)` |

**Parity.** `tsp-report -i chapter4/results/checkpoints --reports markdown latex macros cd` (60 checkpoints, 15 problems)
run twice on the current tree and once on the baseline `2c756e3`; the graphical `plots` artifact is left out because rendering embeds
library versions. 20 files per run: 18 byte-identical and 2 (`tables/benchmark.md`, `tables/benchmark.tex`) identical
after the `Generated: <timestamp>` line is normalised, against the baseline and against the second working-tree run alike;
0 different, 0 missing.
