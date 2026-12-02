---
title: "Knowledge Base Index — GPU Routing Architecture, Statistical Testing, and Tooling"
description: >
  Thematic index of the curated knowledge-base directory covering GPU memory
  hierarchy, CUDA 2-opt parallelization and reduction patterns, Simulated Annealing
  dynamics, Memetic Genetic Algorithms, frequentist/non-parametric statistical
  validation, and Pandoc/LaTeX authoring guides.
created: 2025-01-28
status: final
author:
  - "Lucas Galdino"
  - "Antigravity"
type: guide
scope: global
modifications:
  - date_modified: 2026-11-05
    modifications:
      - description: >
          Rewrote the knowledge-base index after modularizing monolithic guides
          (statistical testing, 2-opt parallelization, Simulated Annealing, and
          GPU hardware/memory regimes) and enforcing repository Markdown standards.
  - date_modified: 2026-11-08
    modifications:
      - description: >
          Indexed `guide-cuda-warp-primitives-and-intrinsics.md` and
          `analysis-crossover-gpu-architecture-and-scaling.md` under GPU architecture
          and metaheuristic algorithm sections.
  - date_modified: 2026-11-09
    modifications:
      - description: >
          Indexed `analysis-gpu-ga-strategies-coalescing-and-divergence.md` under GPU
          architecture and memory hierarchy section.
      - description: >
          Split and indexed `guide-cuda-hardware-bitwise-and-registers.md` and
          `guide-cuda-warp-primitives-and-intrinsics.md`; indexed comprehensive 2-route
          matrix development `analysis-crossover-matrix-formulation-and-mechanics.md`.
      - description: >
          Reindexed the strategy-bottleneck note as `notes_architectural_analysis.md`
          (renamed, translated and standardized) and repaired two `useful_notes/`
          directory links that pointed at a path that does not exist.
  - date_modified: 2026-11-10
    modifications:
      - description: >
          Indexed the Phase 11 audit trio: `analysis-timing-instrumentation-and-warmup.md`
          under synchronization, `analysis-gpu-two-opt-dispatch-and-reduction.md` under
          2-opt, and `analysis-host-side-sampling-bottlenecks.md` under metaheuristics.
      - description: >
          Refreshed the index entries for the audit trio after their first revision pass:
          the timing note now records the full three-call-surface experiment and the
          `currsize` warm-up invariant, and the sampling note records the $n! \to (n-2)!$
          search-space framing. Verified every `useful-notes/` link resolves (no live
          reference to the retired `useful_notes/` directory remains in this index).
  - date_modified: 2026-11-11
    modifications:
      - description: >
          Indexed `analysis-crossover-shared-memory-formats.md` under metaheuristics
          and GPU crossover architecture.
      - description: >
          Indexed `analysis-gpu-tsp-future-improvements.md` covering algorithmic
          extensions (EAX, Or-opt for ATSP, stream-based island models, LKH) and GPU
          micro-optimizations (warp shuffles, padding, persistent threads, read-only cache).
      - description: >
          Indexed `analysis-sample-variance-bessel-correction-and-ddof.md` covering
          Bessel's correction derivation, degrees of freedom, and NumPy ddof semantics.
  - date_modified: 2026-11-22
    modifications:
      - description: >
          Indexed `analysis-host-sync-drain-and-mitigations.md` under GPU architecture,
          memory hierarchy, and synchronization.
  - date_modified: 2026-11-24
    modifications:
      - description: >
          Indexed `analysis-gpu-multi-move-conflict-resolution.md` under parallel
          local search and GPU reductions.
  - date_modified: 2026-11-25
    modifications:
      - description: >
          Indexed `analysis-cvrp-gpu-split-and-deb-statistics.md` under metaheuristics
          and problem formulations (Phase 17 VRP architecture, GPU Prins Split,
          inter-route local search, and Deb feasibility dominance statistics).
  - date_modified: 2026-11-27
    modifications:
      - description: >
          Indexed `guide-strategy-and-operator-naming.md` under metaheuristics and
          software design (representation-infix grammar, multi-variant structural
          qualifiers, capability metadata, and CUDA kernel/header naming rules).
related_files:
  - "[README.md](../README.md)"
  - "[guide-strategy-and-operator-naming.md](./guide-strategy-and-operator-naming.md)"
  - "[analysis-cvrp-gpu-split-and-deb-statistics.md](./analysis-cvrp-gpu-split-and-deb-statistics.md)"
  - "[analysis-timing-instrumentation-and-warmup.md](./analysis-timing-instrumentation-and-warmup.md)"
  - "[analysis-host-sync-drain-and-mitigations.md](./analysis-host-sync-drain-and-mitigations.md)"
  - "[analysis-host-side-sampling-bottlenecks.md](./analysis-host-side-sampling-bottlenecks.md)"
  - "[analysis-2opt-gpu-dispatch-and-reduction.md](./analysis-2opt-gpu-dispatch-and-reduction.md)"
  - "[analysis-gpu-multi-move-conflict-resolution.md](./analysis-gpu-multi-move-conflict-resolution.md)"
  - "[analysis-gpu-ga-strategies-coalescing-and-divergence.md](./analysis-gpu-ga-strategies-coalescing-and-divergence.md)"
  - "[guide-local-search-pipeline-stages.md](../guide-local-search-pipeline-stages.md)"
  - "[analysis-gpu-distance-and-shared-memory-limits.md](./analysis-gpu-distance-and-shared-memory-limits.md)"
  - "[guide-cuda-warp-primitives-and-intrinsics.md](./guide-cuda-warp-primitives-and-intrinsics.md)"
  - "[guide-cuda-hardware-bitwise-and-registers.md](./guide-cuda-hardware-bitwise-and-registers.md)"
  - "[analysis-crossover-matrix-formulation-and-mechanics.md](./analysis-crossover-matrix-formulation-and-mechanics.md)"
  - "[analysis-crossover-shared-memory-formats.md](./analysis-crossover-shared-memory-formats.md)"
  - "[analysis-gpu-tsp-future-improvements.md](./analysis-gpu-tsp-future-improvements.md)"
  - "[analysis-sample-variance-bessel-correction-and-ddof.md](./analysis-sample-variance-bessel-correction-and-ddof.md)"
  - "[guide-statistical-testing-index.md](./guide-statistical-testing-index.md)"
tags:
  - guide/architecture
  - guide/documentation
  - guide/cuda
  - guide/testing
  - algorithm/genetic-algorithm
  - algorithm/two-opt
  - algorithm/simulated-annealing
  - algorithm/tsp
  - analysis/performance
  - analysis/statistics
  - benchmark/gpu
  - notes/cuda
---

# Knowledge base index

Curated technical reference articles, mathematical derivations, and engineering guides for the GPU-accelerated routing solver. For the repository-wide documentation map, see [documentation/README.md](../README.md).

## 1. GPU architecture, memory hierarchy, and synchronization

- [analysis-gpu-distance-and-shared-memory-limits.md](./analysis-gpu-distance-and-shared-memory-limits.md) — Dense VRAM matrix vs on-the-fly coordinate evaluation, Pascal GP107 shared-memory limits, and multi-tour occupancy break-even ($T^* = 2048$).
- [analysis-gpu-memory-latency-and-occupancy.md](./analysis-gpu-memory-latency-and-occupancy.md) — GPU memory latency hierarchy (registers, shared memory, L1/L2, GDDR5), bank conflicts, and 256-byte allocation granularity.
- [analysis-gpu-intra-inter-route-regimes.md](./analysis-gpu-intra-inter-route-regimes.md) — Intra-route (`two_opt_single.cu`), population batch (`two_opt_batch.cu`), and hybrid tiled execution regimes.
- [analysis-gpu-memory-calculation.md](./analysis-gpu-memory-calculation.md) — Analytical upper-bound VRAM sizing formulas across TSPLIB95 problem scales.
- [guide-gpu-vram-guardrails-buffer-pooling.md](./guide-gpu-vram-guardrails-buffer-pooling.md) — Pre-flight `VRAMInsufficientError` checks, persistent scratchpad pooling, P-Data vs P-Task streams, and PCIe Roofline diagnostics.
- [guide-cuda-synchronization-levels.md](./guide-cuda-synchronization-levels.md) — Thread, warp (`__shfl_down_sync`), block (`__syncthreads`), and host-device synchronization primitives.
- [guide-cuda-hardware-bitwise-and-registers.md](./guide-cuda-hardware-bitwise-and-registers.md) — Hardware bit-manipulation intrinsics (`__popc`, `__clz`, `__ffs`, `__brev`), 32-bit register anatomy, 8/16/32/64-bit integer and float width rules, clock cycle latencies by ALU/memory unit, and analysis of discarded compaction alternatives.
- [guide-cuda-warp-primitives-and-intrinsics.md](./guide-cuda-warp-primitives-and-intrinsics.md) — Warp vote and shuffle primitives (`__ballot_sync`, `__shfl_*_sync`), Pascal CC 6.1 vs Volta+ CC 7.0 mask RSVP semantics, sub-warp partitioning, classroom broadcast analogies, and step-by-step stream compaction for Davis Order Crossover.
- [analysis-gpu-ga-strategies-coalescing-and-divergence.md](./analysis-gpu-ga-strategies-coalescing-and-divergence.md) — Memory coalescing in tournament selection (SEL-A/B), warp branch divergence in inversion mutation (INV-A), cost evaluation without shared-memory caps (EVAL-A), and cooperative 2-opt block reversal (2OPT-A).
- [analysis-timing-instrumentation-and-warmup.md](./analysis-timing-instrumentation-and-warmup.md) — The two clocks that synchronize the device: `@time_strategy` as an unconditional `cp.cuda.Event` + `end_evt.synchronize()` barrier versus `PhaseTimer.measure`, why the 2026-11-06 `DP11-7` premise was refuted (the three-call-surface experiment: $260.840\ \text{ms}$ wrapped vs $0.363\ \text{ms}$ enqueue vs $258.725\ \text{ms}$ enqueue-plus-explicit-drain), the 6–8 host-device round trips per `FullGPUModular` generation, `SurvivalStep` async bleed into `host_sync`, `ddof=1` for `phase_share_cv_pct`, warm-up instance isolation for RNG-stream integrity, and deterministic AOT warm-up via `_compile_kernel_cached.cache_info().currsize` (`BUG-25`, `DP11-21`, `DP11-22`).
- [analysis-host-sync-drain-and-mitigations.md](./analysis-host-sync-drain-and-mitigations.md) — Plain-language architectural guide to the `host_sync` (`Sinc.`) timing bucket ($36\%\text{–}95\%$ of wall time in `FullGPUModular` via `_best_cost().get()` draining the async CUDA stream) and four mitigations: batched $K$-generation convergence checks, crossover+mutation fusion and `s_tour` shared-memory caching in candidate-list 2-opt, CUDA Graphs, and device-side RNG.
- [analysis-non-power-of-two-blocks.md](./analysis-non-power-of-two-blocks.md) — Formal proof of orphaned-thread failure modes in non-power-of-two tree reductions.
- [guide-cupy-raw-kernels-optimization.md](./guide-cupy-raw-kernels-optimization.md) — Authoring and compiling custom CUDA C++ `RawKernel` modules in CuPy.
- [notes_cupy_amd_rocm_compatibility.md](./notes_cupy_amd_rocm_compatibility.md) — Portability notes for running CuPy kernels on AMD ROCm / HIP backends.

## 2. Parallel 2-opt local search and GPU reductions

- [analysis-2opt-gpu-performance-modeling.md](./analysis-2opt-gpu-performance-modeling.md) — Symbol table, Pascal GP107 hardware bounds, and analytical runtime/occupancy modeling for 2-opt.
- [analysis-2opt-gpu-parallel-architectures.md](./analysis-2opt-gpu-parallel-architectures.md) — Architectural comparison of HybridNaive, HybridOptimized, and FullGPU 2-opt execution pipelines.
- [analysis-2opt-gpu-reduction-strategies.md](./analysis-2opt-gpu-reduction-strategies.md) — Shared-memory tree reductions, warp-shuffle argmin patterns, and CUB integration trade-offs.
- [analysis-2opt-gpu-kernel-benchmarking.md](./analysis-2opt-gpu-kernel-benchmarking.md) — Micro-benchmark methodology, empirical speedup profiles, and synchronization overhead isolation.
- [analysis-2opt-gpu-literature-attribution.md](./analysis-2opt-gpu-literature-attribution.md) — Mapping implemented CUDA 2-opt choices to Rocki & Suda (2012, 2013) and O'Neil & Burtscher (2015).
- [analysis-2opt-gpu-integration-postmortem.md](./analysis-2opt-gpu-integration-postmortem.md) — Engineering postmortem on integrating GPU 2-opt into the modular strategy pipeline.
- [analysis-2opt-gpu-dispatch-and-reduction.md](./analysis-2opt-gpu-dispatch-and-reduction.md) — Dispatch defects in `LocalSearchGPUTourTwoOpt._improve_grid`: candidate-list bypass and per-generation `h2d_bytes` growth, `int(tour.max())` D2H stalls, dead `s_tour` shared memory in candidate mode, serial `while (left < right)` reversals and one-candidate-per-thread compression in `two_opt_multi_move.cu`, the missing `tour_idx >= num_tours` guard, and the `O(block_size)` serial reduction tail (`BUG-27`, `BUG-29`).
- [analysis-gpu-multi-move-conflict-resolution.md](./analysis-gpu-multi-move-conflict-resolution.md) — Thread-0 greedy disjoint multi-move conflict resolution shared across `two_opt_multi_move.cu` and `three_opt_multi_move.cu` (Rocki & Suda 2012, 2013): `!(tk < mi || mk < ti)` overlap invalidation, `tour[0]` invariance, $\mathcal{O}(\text{block\_size})$ candidate compression, cooperative block reversals (`BUG-29`, `2OPT-A`), and empirical 2-opt/3-opt multi-move vs. `batch` results.
- [analysis-gpu-reduction-patterns.md](./analysis-gpu-reduction-patterns.md) — Deep-dive reference on parallel reduction bug root causes, warp masks, and VRP operator scope.
- [analysis-gpu-performance-bottlenecks.md](./analysis-gpu-performance-bottlenecks.md) — Profiling host-device transfer bottlenecks, python dispatch overhead, and kernel occupancy limits.
- [analysis-3opt.md](./analysis-3opt.md) — 3-opt move anatomy, the redundancy of the exhaustive scan (multiplicity model and closed forms), the GPU cost of the three-edge cases, why mutation tests cannot see cases 1 to 3, and topology limits for open paths and ATSP.

## 3. Metaheuristics, problem formulations, and software design

- [analysis-problem-definition-tsp-cvrp.md](./analysis-problem-definition-tsp-cvrp.md) — Formal mathematical definitions for symmetric/asymmetric TSP and Capacitated VRP (CVRP).
- [analysis-cvrp-gpu-split-and-deb-statistics.md](./analysis-cvrp-gpu-split-and-deb-statistics.md) — Tier-1 multi-attribute VRP (`VRPConstraints`, `int32` TSPLIB95 `nint` parity), 3-representation coexistence, Pascal `sm_61` GPU `PrinsSplitDecoder`, route-disjoint `LocalSearchGPUCVRP`, and Deb (2000) feasibility-aware statistics (`DP17-1`–`DP17-6`).
- [guide-construction-heuristics.md](./guide-construction-heuristics.md) — Nearest Neighbor, Clarke-Wright Savings, and greedy tour construction heuristics.
- [analysis-compiling-tsp-heuristics.md](./analysis-compiling-tsp-heuristics.md) — Performance trade-offs across pure python, NumPy vectorization, JIT compilation, and CUDA kernels.
- [analysis-genetic-algorithm-memetic-lineage.md](./analysis-genetic-algorithm-memetic-lineage.md) — Holland GA -> Moscato Memetic Algorithm lineage, discrete tournament selection math, and strategy composition.
- [analysis-crossover-gpu-architecture-and-scaling.md](./analysis-crossover-gpu-architecture-and-scaling.md) — Order Crossover (OX) scaling analysis ($\mathcal{O}(n)$ CPU hash lookup vs. $\mathcal{O}(n^2)$ naive GPU linear scan `BUG-22`), shared-memory direct-address bitmaps, Pascal GP107 SM occupancy, and 1-warp-per-route cooperative compaction (`DP11-11`).
- [analysis-crossover-matrix-formulation-and-mechanics.md](./analysis-crossover-matrix-formulation-and-mechanics.md) — Mathematical matrix development of the complete GPU Genetic Algorithm pipeline (Evaluation, Selection, Crossover, Mutation, 2-Opt) using a 2-route formulation, proving why dense GEMM ($\mathcal{O}(n^3)$) is rejected in favor of warp streaming ($\mathcal{O}(n)$).
- [analysis-crossover-shared-memory-formats.md](./analysis-crossover-shared-memory-formats.md) — Shared-memory duplicate detection in Order Crossover: Direct Byte Array (Format A) vs. Bitpacked Bitmap (Format B), instruction-level latency, atomic serialization hazards, and GP107 capacity boundaries.
- [analysis-gpu-tsp-future-improvements.md](./analysis-gpu-tsp-future-improvements.md) — Future architectural roadmap for GPU TSP solvers: Edge Assembly Crossover (EAX), 3-opt/Or-opt for ATSP, stream-based island models, LKH variable-neighborhood search, and kernel micro-optimizations (warp shuffle reductions, bank-conflict padding, persistent threads, and texture binding).
- [guide-ga-hyperparameter-tuning.md](./guide-ga-hyperparameter-tuning.md) — Population sizing, crossover/mutation rates, and local-search intensity tuning benchmarks.
- [guide-iso-algorithmic-ga-validation.md](./guide-iso-algorithmic-ga-validation.md) — Protocol for verifying algorithmic equivalence between CPU and GPU Genetic Algorithm implementations.
- [guide-gpu-cpu-comparison-methodology.md](./guide-gpu-cpu-comparison-methodology.md) — Fair benchmarking rules, warm-up handling, stopping criteria, and hardware normalization caveats.
- [analysis-simulated-annealing-foundations.md](./analysis-simulated-annealing-foundations.md) — Talbi's S-Task vs P-Data taxonomy, Metropolis criterion, Kirkpatrick initial temperature, and adaptive cooling.
- [analysis-simulated-annealing-gpu-execution.md](./analysis-simulated-annealing-gpu-execution.md) — CUDA kernel launch latency vs arithmetic intensity, multi-tier SA parallelization, and `ch150` benchmarks.
- [analysis-strategy-hierarchy-and-context-contracts.md](./analysis-strategy-hierarchy-and-context-contracts.md) — Slot-prefixed `StrategyBase` hierarchy, `ProblemContext` GPU cache ownership, and three-tier TSPLIB95 distances.
- [guide-strategy-and-operator-naming.md](./guide-strategy-and-operator-naming.md) — Representation-infix class grammar (`Perm`, `Tour`, `Route`), structural/constraint qualifiers for multi-variant operators, capability metadata enforcement, and three-tier CUDA `.cu`/`.cuh` naming rules.
- [analysis-host-side-sampling-bottlenecks.md](./analysis-host-side-sampling-bottlenecks.md) — Host RNG serialization in crossover and mutation: why `rng.choice(np.arange(...), size=2, replace=False)` per route costs $\mathcal{O}(N \cdot n)$, the rejection-free $\mathcal{O}(1)$-per-pair formula $v = v' + \mathbb{I}[v' \ge u]$, why GPU-only vectorization breaks `OX-A`/`SWAP-A`/`INV-A` bit-identity, and the `_mutation_bounds` versus `_is_closed_cache` topology conflict (`BUG-24`, `DP11-19`, `DP11-20`).
- [notes_average_worst_case_analysis.md](./notes_average_worst_case_analysis.md) — Asymptotic worst-case vs empirical average-case complexity notes for routing heuristics.
- [guide-clean-python-practices.md](./guide-clean-python-practices.md) — Type annotations, protocol-driven design, and clean python conventions used in `src/`.

## 4. Statistical validation suite

- [guide-statistical-testing-index.md](./guide-statistical-testing-index.md) — Master decision tree and navigation hub for the 6-part statistical testing series.
- [guide-statistical-parametric-foundations.md](./guide-statistical-parametric-foundations.md) — Hypothesis testing mechanics, Type I/II errors, confidence intervals, and parametric assumptions.
- [analysis-sample-variance-bessel-correction-and-ddof.md](./analysis-sample-variance-bessel-correction-and-ddof.md) — Mathematical derivation of Bessel's correction, geometric degrees of freedom in $\mathbb{R}^N$, NumPy ddof parameter semantics, and sample size bias quantification in metaheuristic benchmarking.
- [guide-statistical-normality-and-outliers.md](./guide-statistical-normality-and-outliers.md) — Shapiro-Wilk, D'Agostino-Pearson, Q-Q diagnostics, skewness/heavy tails in heuristic costs, and IQR outlier rules.
- [guide-statistical-pairwise-comparisons.md](./guide-statistical-pairwise-comparisons.md) — Paired $t$-test, Welch's $t$-test, Wilcoxon signed-rank, and Mann-Whitney U protocols.
- [guide-statistical-multicomparison-tests.md](./guide-statistical-multicomparison-tests.md) — One-way ANOVA, Friedman aligned/rank tests, Holm/Bonferroni family-wise error control, and omnibus workflows.
- [guide-statistical-demsar-post-hoc-tests.md](./guide-statistical-demsar-post-hoc-tests.md) — Demšar (2006) multi-problem protocol, Nemenyi Critical Difference diagrams, and SciPy `studentized_range` scaling.
- [guide-statistical-effect-sizes-and-power.md](./guide-statistical-effect-sizes-and-power.md) — Cohen's $d$, Cliff's $\delta$, Vargha-Delaney $\hat{A}_{12}$, Kendall's $W$, and sample-size power calculations.
- [analysis-complete-statistical-results.md](./analysis-complete-statistical-results.md) — Empirical statistical benchmark evaluation across CPU, HybridNaive, HybridOpt, and FullGPU solvers.
- [notes_types_of_variables_statistics.md](./notes_types_of_variables_statistics.md) — Nominal, ordinal, interval, and ratio measurement scales mapped to benchmark metrics.

## 5. Literature notes, authoring guides, and LaTeX templates

- [useful-notes/notes_cook2012_pursuit_of_tsp.md](./useful-notes/notes_cook2012_pursuit_of_tsp.md) — Structured reading notes on Cook (2012), *In Pursuit of the Traveling Salesman*.
- [useful-notes/notes_crainic2003_metaheuristics.md](./useful-notes/notes_crainic2003_metaheuristics.md) — Structured reading notes on Crainic & Toulouse (2003), *Parallel Strategies for Meta-Heuristics*.
- [useful-notes/notes_architectural_analysis.md](./useful-notes/notes_architectural_analysis.md) — Diagnosis and resolution log of the six GPU strategy bottlenecks (`OX-A`, `SEL-A`, `INV-A`, `SWAP-A`, `EVAL-A`, `2OPT-A`) plus the shared-memory bitpacking and warp-compaction derivations.
- [guide-latex-math-notation.md](./guide-latex-math-notation.md) — Mathematical typesetting conventions and LaTeX symbol reference for thesis chapters and Markdown docs.
- [guide-pandoc-latex-compilation.md](./guide-pandoc-latex-compilation.md) — Pandoc + LuaLaTeX/XeLaTeX + BibLaTeX build pipeline and troubleshooting guide.
- [guide-mermaid-diagram-authoring.md](./guide-mermaid-diagram-authoring.md) — Supported Mermaid diagram types, label quoting rules, and rendering tips.
- LaTeX templates & cheat sheets (preserved in `tex-docs/`):
  + [tex-docs/CheatSheet.tex](./tex-docs/CheatSheet.tex)
  + [tex-docs/Template.tex](./tex-docs/Template.tex)
