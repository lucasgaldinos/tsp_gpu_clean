#!/usr/bin/env python3
"""Task 18.13: time ratio of the directed 3-opt (`...Asymmetric`) over the symmetric one on a symmetric instance.

One fixed instance: a seeded random `EUC_2D` `TSP` of `--n` cities (default 100) and one fixed random population of
closed tours. Both classes scan exhaustively (`candidate_k=None`; the directed build ignores candidate lists), run
`--iterations` (GPU) or `--cpu-iterations` (CPU) passes of the single-steepest `batch` kernel (GPU) or `best` mode
(CPU), and on a symmetric matrix the
flip prefix `G` is zero, so the two classes must return the same tours: the script reports that equality next to the
ratio `t(directed) / t(symmetric)` for the GPU pair and the CPU pair.

Each timed cell is the median of `--reps` calls after one untimed call (kernel compilation, first-touch allocations).

Usage:
    PYTHONPATH=src .venv/bin/python benchmark_scripts/experiments-and-examples/\
experiment-validating-3opt-and-cohort-integrity/validate_directed_three_opt_time_ratio.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

EXP_DIR: Path = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
  sys.path.insert(0, str(EXP_DIR))

import validation_common as common  # noqa: E402  (sys.path bootstrap above)

common.add_src_to_path()

from algorithms.strategies.local_search import (  # noqa: E402  (src/ on sys.path after the bootstrap)
  LocalSearchCPUTourThreeOpt,
  LocalSearchCPUTourThreeOptAsymmetric,
  LocalSearchGPUTourThreeOpt,
  LocalSearchGPUTourThreeOptAsymmetric,
)
from data_models.problem import Problem  # noqa: E402
from protocols.backend import require_gpu  # noqa: E402
from protocols.problem_context import ProblemContext  # noqa: E402

if TYPE_CHECKING:
  from collections.abc import Sequence


def make_problem(n: int, seed: int) -> Problem:
  """The fixed symmetric `TSP` instance: `n` seeded uniform points, `EUC_2D`."""
  return Problem(
    name=f"seeded_euc2d_{n}",
    dimension=n,
    problem_type="TSP",
    edge_type="EUC_2D",
    coordinates=common.euclidean_coordinates(n, seed),
    distances=None,
  )


def tour_costs(tours: np.ndarray, dist: np.ndarray) -> list[int]:
  """Closed-tour cost of every row of `tours`."""
  nxt = np.roll(tours, -1, axis=1)
  return [int(v) for v in dist[tours, nxt].sum(axis=1)]


def time_pair(
  label: str,
  symmetric: Any,
  directed: Any,
  population: Any,
  context: ProblemContext,
  reps: int,
  sync: Any,
) -> dict[str, Any]:
  """Median ms of both classes on `population`, their outputs, and whether the two outputs are equal."""
  outputs: dict[str, np.ndarray] = {}
  medians: dict[str, float] = {}
  for key, strategy in (("symmetric", symmetric), ("directed", directed)):
    last: list[Any] = []

    def run(strategy: Any = strategy, last: list[Any] = last) -> None:
      last[:] = [strategy.improve_batch(population.copy(), context)]

    run()  # untimed: compilation and first-touch allocations
    medians[key] = common.median_ms(run, reps, sync)
    outputs[key] = np.asarray(last[0].get() if hasattr(last[0], "get") else last[0])
  dist = context.get_cpu_distances().astype(np.int64, copy=False)
  cost_in = tour_costs(np.asarray(population.get() if hasattr(population, "get") else population), dist)
  return {
    "label": label,
    "symmetric_ms": medians["symmetric"],
    "directed_ms": medians["directed"],
    "ratio_directed_over_symmetric": medians["directed"] / medians["symmetric"],
    "outputs_equal": bool(np.array_equal(outputs["symmetric"], outputs["directed"])),
    "mean_cost_in": float(np.mean(cost_in)),
    "mean_cost_symmetric": float(np.mean(tour_costs(outputs["symmetric"], dist))),
    "mean_cost_directed": float(np.mean(tour_costs(outputs["directed"], dist))),
  }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """CLI: the instance, the populations and the pass count are arguments so the README can state them."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--n", type=int, default=100, help="Cities of the seeded EUC_2D instance.")
  parser.add_argument("--seed", type=int, default=7, help="Seed of the coordinates and of the populations.")
  parser.add_argument("--gpu-population", type=int, default=64, help="Tours per GPU call.")
  parser.add_argument("--cpu-population", type=int, default=2, help="Tours per CPU call (the CPU scan is O(n^3)).")
  parser.add_argument("--iterations", type=int, default=10, help="`max_iterations` of the GPU strategies.")
  parser.add_argument("--cpu-iterations", type=int, default=3, help="`max_iterations` of the CPU strategies.")
  parser.add_argument("--reps", type=int, default=3, help="Timed calls per cell (median).")
  parser.add_argument("--skip-cpu", action="store_true", help="Run the GPU pair only.")
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """Time both pairs, print the ratios and write `results/directed_three_opt_time_ratio.json`."""
  args = parse_args(argv)
  problem = make_problem(args.n, args.seed)
  cells: list[dict[str, Any]] = []

  cp = require_gpu()
  gpu_ctx = ProblemContext(problem, xp=cp, seed=0)
  gpu_population = cp.asarray(common.random_permutations(args.gpu_population, args.n, args.seed))
  cells.append(
    time_pair(
      "GPU",
      LocalSearchGPUTourThreeOpt(max_iterations=args.iterations, mode="batch"),
      LocalSearchGPUTourThreeOptAsymmetric(max_iterations=args.iterations, mode="batch"),
      gpu_population,
      gpu_ctx,
      args.reps,
      cp.cuda.Device().synchronize,
    )
  )
  cells[-1]["population"] = args.gpu_population
  cells[-1]["iterations"] = args.iterations

  if not args.skip_cpu:
    cpu_ctx = ProblemContext(problem, xp=np, seed=0)
    cpu_population = common.random_permutations(args.cpu_population, args.n, args.seed)
    cells.append(
      time_pair(
        "CPU",
        LocalSearchCPUTourThreeOpt(max_iterations=args.cpu_iterations),
        LocalSearchCPUTourThreeOptAsymmetric(max_iterations=args.cpu_iterations),
        cpu_population,
        cpu_ctx,
        args.reps,
        None,
      )
    )
    cells[-1]["population"] = args.cpu_population
    cells[-1]["iterations"] = args.cpu_iterations

  for cell in cells:
    print(
      f"{cell['label']}: population={cell['population']} n={args.n} iterations={cell['iterations']} | "
      f"symmetric {cell['symmetric_ms']:.2f} ms, directed {cell['directed_ms']:.2f} ms, "
      f"ratio {cell['ratio_directed_over_symmetric']:.3f}x | outputs equal: {cell['outputs_equal']} | "
      f"mean cost {cell['mean_cost_in']:.0f} -> {cell['mean_cost_symmetric']:.0f} / {cell['mean_cost_directed']:.0f}"
    )
  path = common.write_json(
    "directed_three_opt_time_ratio.json",
    {"n": args.n, "seed": args.seed, "reps": args.reps, "cells": cells},
  )
  print(f"wrote {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
