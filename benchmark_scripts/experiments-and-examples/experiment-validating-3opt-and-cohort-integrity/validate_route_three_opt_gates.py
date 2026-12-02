#!/usr/bin/env python3
"""Task 18.6: accelerated-code gates 1, 5, 7 and 8 for `LocalSearchGPURouteThreeOpt`.

The gates are those of the "Accelerated & Benchmarked Code Gate" table of
`.agents/skills/code-review-and-quality/SKILL.md` (patterns: `references/gpu-and-scientific-computing-review.md`).

- Gate 1, decorator sync audit: median enqueue time per call of `improve_batch.__wrapped__` (the `@time_strategy`
  decorator bypassed) against the decorated `improve_batch`, over `--calls` calls on a resident batch. A ratio near 1
  means the decorator does not block; a ratio far above 1 means a hidden `synchronize()`.
- Gate 5, kernel structural audit: a source analysis of the kernel and of every header it includes, reporting
  `file::function` evidence for (a) the grid guard of the `__global__` entry point, (b) no `__syncthreads` reachable
  from the divergent per-warp code (`warp_route_queue`), (c) no serial `tid == 0` block that holds a loop.
- Gate 7, `warmup()` purity: `context.rng.bit_generator.state`, the strategy RNG state and the h2d / d2h / launch /
  call counters are identical before and after `warmup()`; the un-guarded `_warmup_impl` is run on a twin instance
  as the observation that fails without the guard of `StrategyBase.warmup`.
- Gate 8, lane utilisation and module size: the fraction of warp lanes holding triples for several route lengths, and
  the `wc -l` (newline count) of every module of the operator against the ~600 line ceiling.

Usage:
    PYTHONPATH=src .venv/bin/python benchmark_scripts/experiments-and-examples/\
experiment-validating-3opt-and-cohort-integrity/validate_route_three_opt_gates.py
"""

from __future__ import annotations

import argparse
import copy
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

EXP_DIR: Path = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
  sys.path.insert(0, str(EXP_DIR))

import validation_common as common  # noqa: E402  (sys.path bootstrap above)

common.add_src_to_path()

from algorithms.strategies.local_search.three_opt_route_gpu import (  # noqa: E402  (src/ on sys.path after the bootstrap)
  LocalSearchGPURouteThreeOpt,
)
from data_models.problem import Problem  # noqa: E402
from data_models.vrp_constraints import VRPConstraints  # noqa: E402
from protocols.backend import require_gpu  # noqa: E402
from protocols.problem_context import ProblemContext  # noqa: E402
from utils.gpu_helpers import DISTANCE_KERNELS_DIR, UTILS_KERNELS_DIR  # noqa: E402

if TYPE_CHECKING:
  from collections.abc import Sequence

KERNEL_ENTRY_FILE: str = "three_opt_route_steepest.cu"
#: Include directories of the kernel, in the order of `utils.gpu_helpers.load_kernel`.
INCLUDE_DIRS: tuple[Path, ...] = (common.ROUTE_KERNEL_DIR, UTILS_KERNELS_DIR, DISTANCE_KERNELS_DIR)
#: Root of the divergent per-warp code: warps drain the route queue at different speeds, so no block barrier may hide.
WARP_ROOT: str = "warp_route_queue"
#: Modules of the operator whose size gate 8 reports (the Python class, its kernel and every header it reaches).
LINE_COUNT_MODULES: tuple[Path, ...] = (
  common.ROUTE_KERNEL_DIR.parent / "three_opt_route_gpu.py",
  common.ROUTE_KERNEL_DIR / KERNEL_ENTRY_FILE,
  common.ROUTE_KERNEL_DIR / "intra_route_three_opt.cuh",
  common.ROUTE_KERNEL_DIR / "three_opt_route_triple_space.cuh",
  common.ROUTE_KERNEL_DIR / "three_opt_common.cuh",
  common.ROUTE_KERNEL_DIR / "vrp_route_prefix_buffers.cuh",
)
GOD_FILE_LINES: int = 600

_DEF_PATTERN = re.compile(
  r'^(?:static\s+)?(?:__device__|__global__|extern\s+"C"\s+__global__)[^;{(]*?\b(\w+)\s*\(', re.MULTILINE
)
_INCLUDE_PATTERN = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
_CALL_PATTERN = re.compile(r"\b(\w+)\s*(?:<[^<>()]*>)?\s*\(")
_TID0_PATTERN = re.compile(r"if\s*\(\s*(tid|lane)\s*==\s*0\s*\)")
_LOOP_PATTERN = re.compile(r"\b(for|while)\s*\(")


@dataclass(frozen=True)
class DeviceFunction:
  """One `__device__` / `__global__` function of the kernel sources: where it lives and its comment-free body."""

  name: str
  file: str
  body: str

  @property
  def anchor(self) -> str:
    """`file::function`, the line-drift-proof reference of the report."""
    return f"{self.file}::{self.name}"


def strip_comments(text: str) -> str:
  """Blank out `//` and `/* */` comments, keeping every newline so brace matching ignores commented braces."""

  def blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))

  return re.sub(r"//[^\n]*|/\*.*?\*/", blank, text, flags=re.DOTALL)


def _match_close(text: str, open_index: int, open_char: str, close_char: str) -> int:
  """Index of the delimiter closing the one at `open_index` (`-1` when unbalanced)."""
  depth = 0
  for index in range(open_index, len(text)):
    char = text[index]
    if char == open_char:
      depth += 1
    elif char == close_char:
      depth -= 1
      if depth == 0:
        return index
  return -1


def parse_device_functions(text: str, file: str) -> list[DeviceFunction]:
  """Every column-0 `__device__` / `__global__` function definition of `text` with its brace-matched body."""
  clean = strip_comments(text)
  functions: list[DeviceFunction] = []
  for match in _DEF_PATTERN.finditer(clean):
    close_paren = _match_close(clean, match.end() - 1, "(", ")")
    if close_paren < 0:
      continue
    brace = clean.find("{", close_paren)
    semicolon = clean.find(";", close_paren)
    if brace < 0 or (0 <= semicolon < brace):
      continue  # a declaration, not a definition
    close_brace = _match_close(clean, brace, "{", "}")
    if close_brace > brace:
      functions.append(DeviceFunction(match.group(1), file, clean[brace + 1 : close_brace]))
  return functions


def include_closure(entry: Path) -> dict[str, str]:
  """`file name -> source` of `entry` and every quoted `#include` it reaches through `INCLUDE_DIRS`."""
  sources: dict[str, str] = {}
  pending = [entry]
  while pending:
    path = pending.pop()
    if path.name in sources:
      continue
    sources[path.name] = path.read_text(encoding="utf-8")
    for included in _INCLUDE_PATTERN.findall(strip_comments(sources[path.name])):
      for directory in INCLUDE_DIRS:
        candidate = directory / included
        if candidate.is_file():
          pending.append(candidate)
          break
  return sources


def call_graph(functions: Sequence[DeviceFunction]) -> dict[str, set[str]]:
  """`function name -> names of the kernel-source functions its body calls`."""
  known = {function.name for function in functions}
  return {
    function.name: {name for name in _CALL_PATTERN.findall(function.body) if name in known and name != function.name}
    for function in functions
  }


def reachable(graph: dict[str, set[str]], root: str) -> set[str]:
  """Names reachable from `root` (inclusive) in `graph`."""
  seen: set[str] = set()
  pending = [root]
  while pending:
    name = pending.pop()
    if name in seen:
      continue
    seen.add(name)
    pending.extend(graph.get(name, ()))
  return seen


def guarded_blocks(body: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
  """`(guard, block)` of every `if (tid == 0)` / `if (lane == 0)` in `body`; a brace-less guard owns one statement."""
  blocks: list[tuple[str, str]] = []
  for match in pattern.finditer(body):
    start = match.end()
    while start < len(body) and body[start].isspace():
      start += 1
    if start < len(body) and body[start] == "{":
      end = _match_close(body, start, "{", "}")
      block = body[start + 1 : end] if end > start else ""
    else:
      end = body.find(";", start)
      block = body[start : end + 1] if end >= 0 else ""
    blocks.append((match.group(0), " ".join(block.split())))
  return blocks


def audit_kernel_structure(entry: Path) -> dict[str, Any]:
  """Gate 5: grid guard, `__syncthreads` reachability from the warp code, serial `tid == 0` loops."""
  sources = include_closure(entry)
  functions = [fn for name, text in sources.items() for fn in parse_device_functions(text, name)]
  by_name = {fn.name: fn for fn in functions}
  graph = call_graph(functions)

  guard_pattern = re.compile(r"if\s*\(\s*ind_idx\s*>=\s*batch_size\s*\)\s*\{?\s*return\s*;")
  grid_guards: list[dict[str, str | None]] = []
  for fn in parse_device_functions(sources[entry.name], entry.name):  # the entry file holds only `__global__` kernels
    found = guard_pattern.search(fn.body)
    grid_guards.append({"anchor": fn.anchor, "guard": found.group(0) if found else None})

  warp_reach = sorted(reachable(graph, WARP_ROOT))
  barriers_in_warp_code = [by_name[name].anchor for name in warp_reach if "__syncthreads" in by_name[name].body]
  barrier_functions = sorted(fn.anchor for fn in functions if "__syncthreads" in fn.body)

  serial_blocks: list[dict[str, Any]] = []
  for fn in functions:
    for guard, block in guarded_blocks(fn.body, _TID0_PATTERN):
      serial_blocks.append(
        {"anchor": fn.anchor, "guard": guard, "has_loop": bool(_LOOP_PATTERN.search(block)), "block": block[:90]}
      )

  return {
    "include_closure": sorted(sources),
    "functions_parsed": len(functions),
    "grid_guards": grid_guards,
    "warp_root": WARP_ROOT,
    "warp_reachable_functions": warp_reach,
    "syncthreads_reachable_from_warp_code": barriers_in_warp_code,
    "syncthreads_functions_elsewhere": barrier_functions,
    "serial_guard_blocks": serial_blocks,
    "serial_guard_blocks_with_loop": [b["anchor"] for b in serial_blocks if b["has_loop"]],
  }


def make_cvrp(n_customers: int, seed: int) -> Problem:
  """Seeded Euclidean `CVRP` with the depot in the middle and unit demands (capacity never binds)."""
  rng = np.random.default_rng(seed)
  dim = n_customers + 1
  coords = rng.uniform(0.0, 1000.0, size=(dim, 2))
  coords[0] = [500.0, 500.0]
  demands = np.ones(dim, dtype=np.int64)
  demands[0] = 0
  return Problem(
    name=f"gate_cvrp_{n_customers}",
    dimension=dim,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dim,
    demands=demands,
    constraints=VRPConstraints(capacity=dim, max_route_distance=None, return_to_depot=True),
  )


def make_rows(n_customers: int, rows: int, mean_route_length: int, seed: int) -> np.ndarray:
  """`rows` `0`-delimited rows `[0, r1, 0, ..., 0]` of seeded random customer permutations, uniform route lengths."""
  rng = np.random.default_rng(seed + 1)
  n_routes = max(1, n_customers // mean_route_length)
  batch = np.zeros((rows, n_customers + n_routes + 1), dtype=np.int32)
  for row in batch:
    pos = 1
    for route in np.array_split(rng.permutation(np.arange(1, n_customers + 1, dtype=np.int32)), n_routes):
      row[pos : pos + route.size] = route
      pos += route.size + 1
  return batch


def gate1_decorator_sync(
  strategy: LocalSearchGPURouteThreeOpt, batch: Any, context: ProblemContext, calls: int
) -> dict[str, Any]:
  """Gate 1: enqueue time per call of the raw method against the `@time_strategy` one on a resident batch."""
  cp = require_gpu()
  raw = strategy.improve_batch.__wrapped__  # type: ignore[attr-defined]  # functools.wraps attribute, absent from the Callable type
  decorated = strategy.improve_batch
  raw(strategy, batch, context)
  decorated(batch, context)  # untimed: compilation, workspace allocation
  cp.cuda.Device().synchronize()
  enqueue_ms: dict[str, list[float]] = {"raw": [], "decorated": []}
  drain_ms: dict[str, list[float]] = {"raw": [], "decorated": []}
  for _ in range(3):  # alternate the order so neither variant owns the cold start
    for label, call in (
      ("raw", lambda: raw(strategy, batch, context)),
      ("decorated", lambda: decorated(batch, context)),
    ):
      cp.cuda.Device().synchronize()
      start = time.perf_counter()
      for _ in range(calls):
        call()
      enqueued = time.perf_counter()
      cp.cuda.Device().synchronize()
      drained = time.perf_counter()
      enqueue_ms[label].append((enqueued - start) / calls * 1e3)
      drain_ms[label].append((drained - start) / calls * 1e3)
  med = {label: float(np.median(values)) for label, values in enqueue_ms.items()}
  total = {label: float(np.median(values)) for label, values in drain_ms.items()}
  return {
    "calls_per_round": calls,
    "rounds": 3,
    "raw_enqueue_ms_per_call": med["raw"],
    "decorated_enqueue_ms_per_call": med["decorated"],
    "enqueue_ratio_decorated_over_raw": med["decorated"] / med["raw"],
    "raw_synchronised_ms_per_call": total["raw"],
    "decorated_synchronised_ms_per_call": total["decorated"],
    "synchronised_ratio_decorated_over_raw": total["decorated"] / total["raw"],
  }


def _counters(strategy: LocalSearchGPURouteThreeOpt, context: ProblemContext) -> dict[str, Any]:
  """Snapshot of every state `warmup()` must leave untouched (RNG states, byte / launch / call counters)."""
  return {
    "context_rng_state": copy.deepcopy(context.rng.bit_generator.state),
    "strategy_rng_state": copy.deepcopy(strategy.rng.bit_generator.state),
    "strategy_h2d_bytes": strategy.h2d_bytes,
    "strategy_d2h_bytes": strategy.d2h_bytes,
    "strategy_kernel_launches": strategy.kernel_launches,
    "strategy_call_count": strategy.call_count,
    "strategy_total_elapsed_ms": strategy.total_elapsed_ms,
    "context_h2d_bytes": context.h2d_bytes,
  }


def gate7_warmup_purity(n_customers: int, seed: int) -> dict[str, Any]:
  """Gate 7: `warmup()` leaves RNG states and counters identical; the bare `_warmup_impl` does not."""
  cp = require_gpu()
  problem = make_cvrp(n_customers, seed)

  guarded_ctx = ProblemContext(problem, xp=cp, seed=3)
  guarded = LocalSearchGPURouteThreeOpt(max_iterations=2)
  before = _counters(guarded, guarded_ctx)
  guarded.warmup(guarded_ctx)
  cp.cuda.Device().synchronize()
  after = _counters(guarded, guarded_ctx)

  bare_ctx = ProblemContext(problem, xp=cp, seed=3)
  bare = LocalSearchGPURouteThreeOpt(max_iterations=2)
  bare_before = _counters(bare, bare_ctx)
  bare._warmup_impl(bare_ctx)  # the body `warmup()` wraps, called without its snapshot/restore guard
  cp.cuda.Device().synchronize()
  bare_after = _counters(bare, bare_ctx)

  def diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[Any]]:
    return {key: [a[key], b[key]] for key in a if a[key] != b[key]}

  return {
    "identical_after_warmup": before == after,
    "changed_by_warmup": diff(before, after),
    "kernel_compiled_by_warmup": sorted(map(list, guarded._kernels)),
    "changed_by_bare_warmup_impl": diff(bare_before, bare_after),
    "context_rng_state_before": before["context_rng_state"]["state"],
  }


def lane_utilisation(route_length: int) -> dict[str, float]:
  """Lanes of a warp that own triples, and the share of the 32-lane chunk grid they fill, for `m` customers."""
  triples = math.comb(route_length + 1, 3)
  chunk = math.ceil(triples / 32)
  return {
    "customers": float(route_length),
    "triples": float(triples),
    "triples_per_lane_max": float(chunk),
    "lanes_holding_work": float(min(32, triples)),
    "lane_utilisation": triples / (32 * chunk) if triples else 0.0,
    "first_cut_only_threads_busy_of_128": float(min(128, max(route_length - 1, 0))),
  }


def gate8_lane_and_size(route_lengths: Sequence[int], audit: dict[str, Any]) -> dict[str, Any]:
  """Gate 8: lane utilisation argument and newline counts (`wc -l`) of the operator's modules."""
  lines = {path.name: path.read_bytes().count(b"\n") for path in LINE_COUNT_MODULES}
  return {
    "lane_utilisation_by_route_length": [lane_utilisation(m) for m in route_lengths],
    "serial_tid0_loop_blocks": audit["serial_guard_blocks_with_loop"],
    "wc_l": lines,
    "modules_above_ceiling": {name: count for name, count in lines.items() if count > GOD_FILE_LINES},
    "ceiling": GOD_FILE_LINES,
  }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """CLI: the instance and the call counts stay small so the script runs in well under two minutes."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--n-customers", type=int, default=100, help="Customers of the seeded CVRP.")
  parser.add_argument("--population", type=int, default=64, help="Rows of the resident batch.")
  parser.add_argument("--mean-route-length", type=int, default=10, help="Customers per route.")
  parser.add_argument("--calls", type=int, default=20, help="Calls per timing round (gate 1 needs at least 20).")
  parser.add_argument("--seed", type=int, default=7)
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """Run the four gates, print the evidence and write `results/route_three_opt_gates.json`."""
  args = parse_args(argv)
  cp = require_gpu()

  problem = make_cvrp(args.n_customers, args.seed)
  context = ProblemContext(problem, xp=cp, seed=0)
  batch = cp.asarray(make_rows(args.n_customers, args.population, args.mean_route_length, args.seed))
  strategy = LocalSearchGPURouteThreeOpt(max_iterations=10)

  gate1 = gate1_decorator_sync(strategy, batch, context, args.calls)
  audit = audit_kernel_structure(common.ROUTE_KERNEL_DIR / KERNEL_ENTRY_FILE)
  gate7 = gate7_warmup_purity(args.n_customers, args.seed)
  gate8 = gate8_lane_and_size((2, 3, 5, 10, 20, 34, 68), audit)

  print(
    "gate 1: enqueue/call raw {raw_enqueue_ms_per_call:.3f} ms, decorated {decorated_enqueue_ms_per_call:.3f} ms, "
    "ratio {enqueue_ratio_decorated_over_raw:.3f}; synchronised/call raw {raw_synchronised_ms_per_call:.3f} ms, "
    "decorated {decorated_synchronised_ms_per_call:.3f} ms".format(**gate1)
  )
  print(f"gate 5: grid guards {audit['grid_guards']}")
  print(f"gate 5: warp-reachable functions {audit['warp_reachable_functions']}")
  print(f"gate 5: __syncthreads reachable from {WARP_ROOT}: {audit['syncthreads_reachable_from_warp_code']}")
  print(f"gate 5: __syncthreads elsewhere: {audit['syncthreads_functions_elsewhere']}")
  for block in audit["serial_guard_blocks"]:
    print(f"gate 5: {block['guard']} in {block['anchor']} loop={block['has_loop']} :: {block['block']}")
  print(f"gate 7: identical after warmup(): {gate7['identical_after_warmup']} (changed: {gate7['changed_by_warmup']})")
  print(f"gate 7: changed by the bare _warmup_impl: {sorted(gate7['changed_by_bare_warmup_impl'])}")
  for row in gate8["lane_utilisation_by_route_length"]:
    old_threads = int(row["first_cut_only_threads_busy_of_128"])
    print(
      f"gate 8: m={int(row['customers']):>3} triples={int(row['triples']):>6}"
      f" lanes with work={int(row['lanes_holding_work']):>2} lane utilisation={row['lane_utilisation']:.3f}"
      f" (first-cut-only kernel: {old_threads}/128 threads)"
    )
  print(f"gate 8: wc -l {gate8['wc_l']}; above {GOD_FILE_LINES}: {gate8['modules_above_ceiling']}")

  path = common.write_json(
    "route_three_opt_gates.json",
    {
      "gate1": gate1,
      "gate5": audit,
      "gate7": gate7,
      "gate8": gate8,
      "population": args.population,
      "n_customers": args.n_customers,
    },
  )
  print(f"wrote {path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
