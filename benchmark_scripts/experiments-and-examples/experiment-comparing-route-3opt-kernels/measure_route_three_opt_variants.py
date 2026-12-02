#!/usr/bin/env python3
"""Time the intra-route 3-opt kernel variants on two route-length regimes.

Compares the experiment variants of [gpu_route_three_opt_variants.py](./gpu_route_three_opt_variants.py): `S` (segmented
block, one block per individual), `C` (warp per route) and `C-hybrid` (warp per route, whole block above
`hybrid_threshold` customers). The `src/` class is `C` / `C-hybrid` itself, so it is not a column of this table.

Regimes (population `P`, `max_iterations` passes, `n` customers, mean route length `m`):
  - `uniform`: every route holds `m` customers (the last ones absorb the remainder), so warps and blocks see the
    same work per route.
  - `random-cut`: `n // m - 1` cut points drawn uniformly at random, so route lengths are exponential-like with a
    long tail of large routes that dominate the `O(m^3)` scan and unbalance one-warp-per-route kernels.

Each cell is the median wall time of one `improve_batch` call over `--reps` repetitions after one untimed launch that
compiles the kernel (the `O(n^3)` `warmup` probe is never run).

Usage:
    PYTHONPATH=src .venv/bin/python benchmark_scripts/experiments-and-examples/experiment-comparing-route-3opt-kernels/\
measure_route_three_opt_variants.py --json results/variants.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

EXP_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = EXP_DIR.parents[2]
for _path in (REPO_ROOT / "src", EXP_DIR):
  if str(_path) not in sys.path:
    sys.path.insert(0, str(_path))

from data_models.problem import Problem  # noqa: E402
from data_models.vrp_constraints import VRPConstraints  # noqa: E402
from protocols.backend import require_gpu  # noqa: E402
from protocols.problem_context import ProblemContext  # noqa: E402

if TYPE_CHECKING:
  from collections.abc import Sequence

#: Hybrid thresholds registered in `configs/algorithms.json`; each is its own variant column.
HYBRID_THRESHOLDS: tuple[int, ...] = (32, 64, 128)
REGIMES: tuple[str, ...] = ("uniform", "random-cut")


def make_problem(n_cust: int, seed: int) -> Problem:
  """Random Euclidean `CVRP` instance with the depot in the middle and unit demands (capacity never binds)."""
  rng = np.random.default_rng(seed)
  dim = n_cust + 1
  coords = rng.uniform(0.0, 1000.0, size=(dim, 2))
  coords[0] = [500.0, 500.0]
  demands = np.ones(dim, dtype=np.int64)
  demands[0] = 0
  constraints = VRPConstraints(capacity=dim, max_route_distance=None, return_to_depot=True)
  return Problem(
    name=f"route_variants_{n_cust}",
    dimension=dim,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dim,
    demands=demands,
    constraints=constraints,
  )


def make_batch(n_cust: int, rows: int, mean_len: int, regime: str, seed: int) -> np.ndarray:
  """Return `rows` `0`-delimited rows `[0, r1, 0, r2, ..., 0]` of random customer permutations."""
  rng = np.random.default_rng(seed + 1)
  n_routes = max(1, n_cust // mean_len)
  width = n_cust + n_routes + 1
  batch = np.zeros((rows, width), dtype=np.int32)
  for row_idx in range(rows):
    customers = rng.permutation(np.arange(1, n_cust + 1, dtype=np.int32))
    if regime == "uniform":
      routes = np.array_split(customers, n_routes)
    else:
      cuts = np.sort(rng.choice(np.arange(1, n_cust), size=n_routes - 1, replace=False))
      routes = np.split(customers, cuts)
    pos = 1
    for route in routes:
      batch[row_idx, pos : pos + route.size] = route
      pos += route.size + 1
  return batch


def route_lengths(batch: np.ndarray) -> list[int]:
  """Lengths of every maximal non-zero run of the first rows of `batch`."""
  lengths: list[int] = []
  for row in batch[:10]:
    run = 0
    for value in row:
      if value != 0:
        run += 1
      elif run:
        lengths.append(run)
        run = 0
    if run:
      lengths.append(run)
  return lengths


def batch_cost(batch: np.ndarray, dist: np.ndarray) -> int:
  """Total closed-route cost of every row: consecutive `(row[p], row[p + 1])` pairs, `0 -> 0` costs nothing."""
  return int(dist[batch[:, :-1], batch[:, 1:]].sum())


def make_strategy(name: str, iterations: int, tpb: int) -> Any:
  """Instantiate one variant by name (`S`, `C` or `C-hybrid-<threshold>`); experiment classes load lazily."""
  import gpu_route_three_opt_variants as variants

  if name == "S":
    return variants.LocalSearchGPURouteThreeOptSegmentedBlock(max_iterations=iterations, threads_per_block=tpb)
  if name == "C":
    return variants.LocalSearchGPURouteThreeOptWarpPerRoute(max_iterations=iterations, threads_per_block=tpb)
  prefix = "C-hybrid-"
  if name.startswith(prefix):
    return variants.LocalSearchGPURouteThreeOptWarpBlockHybrid(
      max_iterations=iterations, threads_per_block=tpb, hybrid_threshold=int(name[len(prefix) :])
    )
  raise ValueError(f"unknown variant {name!r}")


def time_call(strategy: Any, d_batch: Any, ctx: ProblemContext, reps: int) -> tuple[float, Any]:
  """Median wall time in ms of `improve_batch` on fresh copies of `d_batch`, and the last output."""
  cp = require_gpu()
  out = None
  times: list[float] = []
  for _ in range(reps):
    x = d_batch.copy()
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    out = strategy.improve_batch(x, ctx)
    cp.cuda.Device().synchronize()
    times.append((time.perf_counter() - t0) * 1e3)
  return statistics.median(times), out


def describe_device() -> str:
  """One line naming the GPU, its SM count and compute capability (the numbers below are only valid for it)."""
  cp = require_gpu()
  props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
  name = props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
  return f"GPU: {name} | SMs: {props['multiProcessorCount']} | compute capability: {props['major']}.{props['minor']}"


def measure(args: argparse.Namespace) -> dict[str, Any]:
  """Run every `(n, regime, variant, tpb)` cell and return the nested result mapping."""
  cp = require_gpu()
  print(describe_device(), flush=True)
  results: dict[str, Any] = {}
  for n_cust in args.ns:
    problem = make_problem(n_cust, seed=args.seed)
    ctx = ProblemContext(problem, xp=cp, seed=0)
    dist = ctx.get_cpu_distances().astype(np.int64, copy=False)
    for regime in args.regimes:
      batch = make_batch(n_cust, args.population, args.mean_route_length, regime, args.seed)
      lens = route_lengths(batch)
      d_batch = cp.asarray(batch)
      cost_in = batch_cost(batch, dist)
      for tpb in args.tpb:
        for name in args.variants:
          strategy = make_strategy(name, args.iterations, tpb)
          strategy.improve_batch(d_batch.copy(), ctx)  # untimed: compiles the kernel for this specialisation
          cp.cuda.Device().synchronize()
          ms, out = time_call(strategy, d_batch, ctx, args.reps)
          cost_out = batch_cost(np.asarray(out.get()), dist)
          key = f"{n_cust}|{regime}|{name}|{tpb}"
          results[key] = {
            "n": n_cust,
            "regime": regime,
            "variant": name,
            "tpb": tpb,
            "ms": ms,
            "route_len_mean": float(np.mean(lens)),
            "route_len_max": int(max(lens)),
            "cost_in": cost_in,
            "cost_out": cost_out,
          }
          print(
            f"n={n_cust:>5} {regime:<10} {name:<14} tpb={tpb:>3} | {ms:>9.2f} ms "
            f"(mean m={np.mean(lens):.1f}, max m={max(lens)}, cost {cost_in} -> {cost_out})",
            flush=True,
          )
  return results


def render_table(results: dict[str, Any], args: argparse.Namespace) -> str:
  """Markdown table `ms/call`: one row per `(variant, tpb)`, one column per `(n, regime)`."""
  columns = [(n, regime) for regime in args.regimes for n in args.ns]
  header = "| variant | tpb | " + " | ".join(f"{regime} n={n}" for n, regime in columns) + " |"
  rule = "|" + "---|" * (len(columns) + 2)
  lines = [header, rule]
  for name in args.variants:
    for tpb in args.tpb:
      cells = [f"{results[f'{n}|{regime}|{name}|{tpb}']['ms']:.2f}" for n, regime in columns]
      lines.append(f"| {name} | {tpb} | " + " | ".join(cells) + " |")
  return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """CLI of the measurement script."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--ns", type=int, nargs="+", default=[100, 1000, 2000], help="Customers per instance.")
  parser.add_argument("--population", type=int, default=100, help="Individuals (rows) per call.")
  parser.add_argument("--iterations", type=int, default=10, help="`max_iterations` of every strategy.")
  parser.add_argument("--reps", type=int, default=5, help="Timed calls per cell (median reported).")
  parser.add_argument("--mean-route-length", type=int, default=10, help="Mean customers per route.")
  parser.add_argument("--tpb", type=int, nargs="+", default=[32, 128], help="`threads_per_block` values to time.")
  parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
  parser.add_argument(
    "--variants",
    nargs="+",
    default=["S", "C", *(f"C-hybrid-{t}" for t in HYBRID_THRESHOLDS)],
    help="Variant names: S, C, C-hybrid-<threshold>.",
  )
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--json", type=Path, default=None, help="Write the raw cells to this JSON file.")
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """Run the measurement and print the table."""
  args = parse_args(argv)
  results = measure(args)
  print()
  print(render_table(results, args))
  if args.json is not None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
