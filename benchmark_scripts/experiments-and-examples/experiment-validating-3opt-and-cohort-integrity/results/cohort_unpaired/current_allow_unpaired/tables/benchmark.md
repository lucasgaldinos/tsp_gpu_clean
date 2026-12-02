# Benchmark

Generated: 2026-12-02 13:13:23

## Table 1: Summary Statistics by Problem

| Problem | Algorithm | Mean Cost | Std Dev | Gap (%) | Mean Time (s) | Speedup |
|:--------|:----------|----------:|--------:|--------:|--------------:|--------:|
| eil51 | CPU | 428.53 | 1.20 | 0.59 | 1.65 | 1.00x |
| eil51 | FullGPUModular | 428.70 | 1.06 | 0.63 | 0.02 | 101.02x |

*Note: Speedup calculated relative to CPU.*

> [!WARNING]
> Unpaired cohort exception (`--allow-unpaired-cohort`): the paired tests below truncate to the common prefix of runs for the checkpoints listed here.
> - problem 'eil51': raw_seeds differ over the common prefix of 30 run(s): eil51_CPU.json=[42, 43, ..., 71] (30 seeds); eil51_FullGPUModular.json=[1042, 1043, ..., 1071] (30 seeds)

## Table 2: Algorithm Performance Comparison (All Problems)

| Algorithm | Mean Gap (%) | Std Gap | Mean Time (s) | Std Time | Avg Speedup |
|:----------|-------------:|--------:|--------------:|---------:|------------:|
| CPU | 0.59 | 0.00 | 1.65 | 0.00 | 1.00x |
| FullGPUModular | 0.63 | 0.00 | 0.02 | 0.00 | 101.02x (n=1) |

## Table 4: Average Phase Timings and Relative Share Breakdown

Phase execution times (ms), relative share of wall time (%), and CV (%) across repetitions.

| Problem | Algorithm | Wall (ms) | Init (%) | Sel (%) | CX (%) | Mut (%) | Eval (%) | LS (%) | Surv (%) | Host Sync (%) | Sum/Wall (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eil51 | CPU | 1653.6 | 0.1% (CV 41.5%) | 0.0% (CV 12.8%) | 3.5% (CV 6.6%) | 0.0% (CV 11.7%) | 0.0% (CV 11.0%) | 96.3% (CV 0.2%) | 0.0% (CV 12.3%) | 0.0% (CV 17.2%) | 100.0% |
| eil51 | FullGPUModular | 16.4 | 7.8% (CV 41.6%) | 7.8% (CV 10.0%) | 8.4% (CV 10.2%) | 10.0% (CV 8.2%) | 5.0% (CV 13.8%) | 8.5% (CV 12.8%) | 9.8% (CV 9.2%) | 41.1% (CV 11.3%) | 98.3% |

> [!WARNING]
> **Runtime Floor Warning:** Executions with mean runtime < 100 ms exhibit elevated
> relative host synchronization and dispatch overhead (~0.5-1.0 ms fixed latency).
> Phase shares for sub-100ms runs should be interpreted with caution.