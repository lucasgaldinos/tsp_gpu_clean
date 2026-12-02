"""Scan-order contract of the exhaustive 3-opt neighbourhood and `skip_redundant_two_opt_cases` (`DP18-5`).

The cost-only tests of `test_unit_three_opt_cpu.py` and `test_unit_three_opt_gpu.py` cannot see
the order in which `(i, j, k, case)` triples are scanned: two different moves with the same
delta give the same cost but different arrays. This module compares the ARRAY a pass returns
with a python reference that walks the documented order (`analysis-3opt.md` sections 4 and 5).

Within one anchor `i`, both backends scan `(j, k, case)` in increasing order, with case 1 at
`k = j` placed before the `k` loop, and strict `<` keeps the first minimum. ACROSS anchors the
orders differ:

- CPU: increasing `i`.
- GPU: anchors are strided over the block (`i = tid, tid + B, ...`), each thread keeps its first
  minimum, and the election keeps the smallest thread on equal deltas. The order is therefore
  `(i mod B, i)`, with `B = prev_power_of_2(min(threads_per_block, max_anchors))`.

The two orders coincide when the anchor count is at most `B`. CPU/GPU parity is by cost; the
arrays may differ only on a cross-anchor tie. The reference recomputes full tour costs from
explicit segment arrangements, so it shares no delta formula with the strategies under test.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPUTourThreeOpt, LocalSearchGPUTourThreeOpt
from data_models.problem import Problem
from protocols.backend import require_gpu
from protocols.problem_context import ProblemContext
from utils.gpu_helpers import prev_power_of_2

if TYPE_CHECKING:
  from algorithms.strategies.local_search import ThreeOptGPUMode

#: Segment arrangements per case, as `(S1 reversed?, S2 reversed?, S2 before S1?)`.
_ARRANGEMENTS: dict[int, tuple[bool, bool, bool]] = {
  1: (True, False, False),
  2: (False, True, False),
  3: (True, True, True),
  4: (True, True, False),
  5: (False, False, True),
  6: (True, False, True),
  7: (False, True, True),
}

_FLAGS: list[bool] = [False, True]

#: Default `threads_per_block` of `LocalSearchGPUTourThreeOpt`.
_THREADS_PER_BLOCK: int = 256

#: Route lengths whose anchor count is at most `B`: GPU and CPU anchor orders coincide.
_CYCLIC_ONE_ANCHOR: int = 16
_DEPOT_BOUNDED_ONE_ANCHOR: int = 19
#: Route lengths where at least one GPU thread owns two anchors: the orders differ.
_CYCLIC_MULTI_ANCHOR: int = 20
_DEPOT_BOUNDED_MULTI_ANCHOR: int = 22

#: `(route length n, has_depot_endpoints)` for the GPU order tests; the first two have one anchor per thread.
_GPU_SIZES: list[tuple[int, bool]] = [
  (_CYCLIC_ONE_ANCHOR, False),
  (_DEPOT_BOUNDED_ONE_ANCHOR, True),
  (_CYCLIC_MULTI_ANCHOR, False),
  (_DEPOT_BOUNDED_MULTI_ANCHOR, True),
]

#: Seeds at which the increasing-`i` and `(i mod B, i)` orders select different arrays on the
#: multi-anchor sizes (found by search over 200 seeds; the sanity test below re-asserts it).
_DIFFERING_SEEDS: dict[bool, tuple[int, ...]] = {False: (31, 39), True: (15, 24, 31)}

_SIZE_IDS: list[str] = [
  f"{'depot_endpoints' if has_depot_endpoints else 'cyclic'}-n{n}" for n, has_depot_endpoints in _GPU_SIZES
]


def _route_cost(route: list[int], matrix: np.ndarray, *, has_depot_endpoints: bool) -> int:
  """Recompute cost edge by edge: cyclic wrap-around, or open sequence for depot-bounded routes."""
  last = len(route) - 1 if has_depot_endpoints else len(route)
  return sum(int(matrix[route[k], route[(k + 1) % len(route)]]) for k in range(last))


def _anchor_count(n: int, *, has_depot_endpoints: bool) -> int:
  """Return how many first cuts `i` the exhaustive scan visits: `i <= k_max - 2`."""
  return (n - 3) if has_depot_endpoints else (n - 2)


def _gpu_block_size(n: int, *, has_depot_endpoints: bool) -> int:
  """Return `B` as `LocalSearchGPUTourThreeOpt._launch_geometry` derives it (`max_anchors` rule)."""
  max_anchors = max(1, n - 3) if has_depot_endpoints else n
  return prev_power_of_2(min(_THREADS_PER_BLOCK, max_anchors), min_val=1, max_val=256)


def _max_anchors_per_thread(n: int, *, has_depot_endpoints: bool) -> int:
  """Return the largest number of anchors one GPU thread owns (`i = tid, tid + B, ...`)."""
  block = _gpu_block_size(n, has_depot_endpoints=has_depot_endpoints)
  return -(-_anchor_count(n, has_depot_endpoints=has_depot_endpoints) // block)


def _scan_reference(
  route: list[int],
  matrix: np.ndarray,
  *,
  has_depot_endpoints: bool,
  skip_cases_2_3: bool,
  block_size: int | None = None,
) -> list[int]:
  """Return the array the documented scan order selects for one pass (the input when no move improves).

  Within an anchor: `j` ascending, case 1 (only when `j > i + 1`) before the `k` loop, then `k`
  ascending and the cases `2..7`. A candidate replaces the incumbent only when its delta is
  strictly smaller. Anchors are visited by increasing `i` (CPU) or, when `block_size` is given, by
  `(i mod block_size, i)` (GPU: smallest thread first, increasing anchors inside the thread).
  With `skip_cases_2_3` the per-triple cases 2 and 3 are not visited.
  """
  n = len(route)
  k_max = n - 2 if has_depot_endpoints else n - 1
  base = _route_cost(route, matrix, has_depot_endpoints=has_depot_endpoints)
  best_delta = 0
  best = list(route)

  def offer(i: int, j: int, k: int, case: int) -> None:
    nonlocal best_delta, best
    rev1, rev2, swap = _ARRANGEMENTS[case]
    s1, s2 = route[i + 1 : j + 1], route[j + 1 : k + 1]
    first, second = (s1[::-1] if rev1 else s1), (s2[::-1] if rev2 else s2)
    candidate = route[: i + 1] + (second + first if swap else first + second) + route[k + 1 :]
    delta = _route_cost(candidate, matrix, has_depot_endpoints=has_depot_endpoints) - base
    if delta < best_delta:
      best_delta, best = delta, candidate

  anchors = list(range(k_max - 1))
  if block_size is not None:
    anchors.sort(key=lambda anchor: (anchor % block_size, anchor))
  for i in anchors:
    for j in range(i + 1, k_max):
      if j > i + 1:
        offer(i, j, j, 1)
      for k in range(j + 1, k_max + 1):
        for case in range(2, 8):
          if skip_cases_2_3 and case in (2, 3):
            continue
          if case == 2 and k == j + 1:
            continue  # |S2| = 1: reversing one stop changes nothing
          if case == 3 and not has_depot_endpoints and i == 0 and k == n - 1:
            continue  # reversing everything but `a` keeps the cycle
          offer(i, j, k, case)
  return best


def _tie_heavy_matrix(n: int, seed: int) -> np.ndarray:
  """Return a symmetric `int32` matrix with values in `1..2`, so many moves share one delta."""
  upper = np.triu(np.random.default_rng(seed).integers(1, 3, size=(n, n)), k=1)
  return (upper + upper.T).astype(np.int32)


def _explicit_problem(name: str, matrix: np.ndarray, *, has_depot_endpoints: bool) -> Problem:
  """Build an `EXPLICIT` `TSP` (cyclic tours) or `CVRP` (depot-bounded routes) problem."""
  n = int(matrix.shape[0])
  if not has_depot_endpoints:
    return Problem(name=name, dimension=n, problem_type="TSP", edge_type="EXPLICIT", coordinates=None, distances=matrix)
  demands = np.ones(n, dtype=np.int64)
  demands[0] = 0
  return Problem(
    name=name,
    dimension=n,
    problem_type="CVRP",
    edge_type="EXPLICIT",
    coordinates=None,
    distances=matrix,
    capacity=1000,
    demands=demands,
  )


def _random_route(dimension: int, seed: int, *, has_depot_endpoints: bool) -> list[int]:
  """Return a random cyclic permutation of `0..dimension-1`, or a depot-bounded `[0, ..., 0]` route."""
  rng = np.random.default_rng(500 + seed)
  if has_depot_endpoints:
    return [0, *(int(v) for v in rng.permutation(np.arange(1, dimension))), 0]
  return [int(v) for v in rng.permutation(dimension)]


def _circle_problem(n: int) -> Problem:
  """Return `n` points on a circle: convex position, so the optimal cycle is the circle order."""
  angles = 2.0 * np.pi * np.arange(n) / n
  coords = 100_000.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
  return Problem(
    name=f"circle_{n}",
    dimension=n,
    problem_type="TSP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=None,
    demands=None,
  )


def _planted_tour(n: int, p: int) -> list[int]:
  """Return the circle order with its tail `t[p + 1 .. n - 1]` reversed."""
  circle = list(range(n))
  return circle[: p + 1] + circle[p + 1 :][::-1]


def _cpu_pass(route: list[int], context: ProblemContext, *, skip: bool, candidate_k: int | None = None) -> list[int]:
  """Run one CPU `best` pass and return the resulting array as a list."""
  strategy = LocalSearchCPUTourThreeOpt(
    max_iterations=1, mode="best", candidate_k=candidate_k, skip_redundant_two_opt_cases=skip
  )
  return [int(v) for v in strategy.improve(np.asarray(route, dtype=np.int32), context)]


def _gpu_pass(
  route: list[int], context: ProblemContext, mode: ThreeOptGPUMode, *, skip: bool, candidate_k: int | None = None
) -> list[int]:
  """Run one GPU pass and return the resulting array as a list."""
  strategy = LocalSearchGPUTourThreeOpt(
    max_iterations=1, mode=mode, candidate_k=candidate_k, skip_redundant_two_opt_cases=skip
  )
  return [int(v) for v in np.asarray(strategy.improve(np.asarray(route, dtype=np.int32), context))]


def test_gpu_anchor_geometry_preconditions_hold_for_the_chosen_sizes() -> None:
  """WHAT: the anchors-per-thread arithmetic of the GPU order tests, for the four route lengths used.

  WHY: the multi-anchor cases only exercise the `(i mod B, i)` order while some thread owns at
  least two anchors; if the `B` rule changes they would silently degrade to the CPU order.

  EXPECTED: one anchor per thread for the first two sizes, at least two for the last two.
  """
  assert _max_anchors_per_thread(_CYCLIC_ONE_ANCHOR, has_depot_endpoints=False) == 1
  assert _max_anchors_per_thread(_DEPOT_BOUNDED_ONE_ANCHOR, has_depot_endpoints=True) == 1
  assert _max_anchors_per_thread(_CYCLIC_MULTI_ANCHOR, has_depot_endpoints=False) >= 2
  assert _max_anchors_per_thread(_DEPOT_BOUNDED_MULTI_ANCHOR, has_depot_endpoints=True) >= 2


@pytest.mark.parametrize(
  ("n", "has_depot_endpoints"), [(_CYCLIC_MULTI_ANCHOR, False), (_DEPOT_BOUNDED_MULTI_ANCHOR, True)]
)
def test_cpu_and_gpu_anchor_orders_select_different_arrays_on_pinned_tie_heavy_instances(
  n: int, has_depot_endpoints: bool
) -> None:
  """WHAT: the python reference in increasing-`i` order versus `(i mod B, i)` order on the pinned seeds.

  WHY: if both orders always agreed, the multi-anchor GPU tests could not tell the two apart.

  EXPECTED: the arrays differ for every pinned seed, while the pass costs are equal
  (CPU/GPU parity is by cost; arrays may differ only on a cross-anchor tie).
  """
  dimension = n - 1 if has_depot_endpoints else n
  block = _gpu_block_size(n, has_depot_endpoints=has_depot_endpoints)
  for seed in _DIFFERING_SEEDS[has_depot_endpoints]:
    matrix = _tie_heavy_matrix(dimension, seed)
    route = _random_route(dimension, seed, has_depot_endpoints=has_depot_endpoints)
    cpu_order = _scan_reference(route, matrix, has_depot_endpoints=has_depot_endpoints, skip_cases_2_3=False)
    gpu_order = _scan_reference(
      route, matrix, has_depot_endpoints=has_depot_endpoints, skip_cases_2_3=False, block_size=block
    )
    assert _route_cost(cpu_order, matrix, has_depot_endpoints=has_depot_endpoints) == _route_cost(
      gpu_order, matrix, has_depot_endpoints=has_depot_endpoints
    )
    assert cpu_order != gpu_order, f"seed={seed}: the two anchor orders no longer select different arrays"


@pytest.mark.parametrize("skip", _FLAGS, ids=["full", "reduced"])
@pytest.mark.parametrize(("n", "has_depot_endpoints"), _GPU_SIZES, ids=_SIZE_IDS)
def test_cpu_best_pass_returns_the_documented_scan_order_array(n: int, has_depot_endpoints: bool, skip: bool) -> None:
  """WHAT: one CPU `best` pass on tie-heavy instances (12 seeds + pinned) versus the increasing-`i` reference.

  WHY: with values in `1..2` many moves share the steepest delta, so the array depends on the
  tie-breaking order; a cost-only comparison cannot see a different but equally good move.

  EXPECTED: `array_equal` with the reference for every seed. Closed routes pass `candidate_k=5`,
  which is inadmissible there, so the flag must still govern the exhaustive scan that runs.
  """
  dimension = n - 1 if has_depot_endpoints else n
  for seed in (*range(12), *_DIFFERING_SEEDS[has_depot_endpoints]):
    matrix = _tie_heavy_matrix(dimension, seed)
    context = ProblemContext(
      _explicit_problem(f"order_{seed}", matrix, has_depot_endpoints=has_depot_endpoints), xp=np, seed=seed
    )
    route = _random_route(dimension, seed, has_depot_endpoints=has_depot_endpoints)
    expected = _scan_reference(route, matrix, has_depot_endpoints=has_depot_endpoints, skip_cases_2_3=skip)
    got = _cpu_pass(route, context, skip=skip, candidate_k=5 if has_depot_endpoints else None)
    assert got == expected, f"n={n} seed={seed} skip={skip}"


@pytest.mark.gpu
@pytest.mark.parametrize("skip", _FLAGS, ids=["full", "reduced"])
@pytest.mark.parametrize(("n", "has_depot_endpoints"), _GPU_SIZES, ids=_SIZE_IDS)
@pytest.mark.parametrize("mode", ["batch", "naive"])
def test_gpu_best_improvement_pass_returns_the_documented_scan_order_array(
  mode: ThreeOptGPUMode, n: int, has_depot_endpoints: bool, skip: bool
) -> None:
  """WHAT: one GPU `batch` / `naive` pass on tie-heavy instances (12 seeds plus the pinned ones) versus `(i mod B, i)`.

  WHY: each thread keeps its first minimum by strict `<` over its strided anchors, and the block
  election keeps the smallest thread on equal deltas, so the cross-anchor order is `(i mod B, i)`,
  not increasing `i`. The sizes with two anchors per thread are where the two differ. `naive` uses
  the same `_launch_geometry`. `multi_move` is not covered: its first applied move follows this order,
  but the next ones come from repeated election with conflict retirement, which this single-move
  reference does not model.

  EXPECTED: `array_equal` with the reference for every seed; depot-bounded routes request `candidate_k=5`.
  """
  cp = require_gpu()
  dimension = n - 1 if has_depot_endpoints else n
  block = _gpu_block_size(n, has_depot_endpoints=has_depot_endpoints)
  for seed in (*range(12), *_DIFFERING_SEEDS[has_depot_endpoints]):
    matrix = _tie_heavy_matrix(dimension, seed)
    context = ProblemContext(
      _explicit_problem(f"order_{seed}", matrix, has_depot_endpoints=has_depot_endpoints), xp=cp, seed=seed
    )
    route = _random_route(dimension, seed, has_depot_endpoints=has_depot_endpoints)
    expected = _scan_reference(
      route, matrix, has_depot_endpoints=has_depot_endpoints, skip_cases_2_3=skip, block_size=block
    )
    got = _gpu_pass(route, context, mode, skip=skip, candidate_k=5 if has_depot_endpoints else None)
    assert got == expected, f"n={n} seed={seed} mode={mode} skip={skip}"


@pytest.mark.parametrize("p", [2, 5, _CYCLIC_ONE_ANCHOR - 3])
def test_cpu_planted_closing_edge_two_opt_returns_canonical_then_mirrored_array(p: int) -> None:
  """WHAT: circle tour with its tail reversed after position `p >= 2`; the best move cuts the closing edge.

  WHY: the same cycle is reachable as the canonical array (case 2 at anchor 0) or its mirror
  (case 6 at `(0, p, n - 1)`); only the scan order decides which one the pass returns.

  EXPECTED: `False` returns `[0, 1, ..., n - 1]`; `True` returns `[0, n - 1, ..., 1]`.
  """
  n = _CYCLIC_ONE_ANCHOR
  context = ProblemContext(_circle_problem(n), xp=np, seed=1)
  matrix = context.get_cpu_distances()
  planted = _planted_tour(n, p)
  canonical = list(range(n))
  mirrored = [0, *range(n - 1, 0, -1)]

  assert _cpu_pass(planted, context, skip=False) == canonical
  assert _cpu_pass(planted, context, skip=True) == mirrored
  assert _scan_reference(planted, matrix, has_depot_endpoints=False, skip_cases_2_3=False) == canonical
  assert _scan_reference(planted, matrix, has_depot_endpoints=False, skip_cases_2_3=True) == mirrored


@pytest.mark.gpu
@pytest.mark.parametrize("p", [2, 5, _CYCLIC_ONE_ANCHOR - 3])
@pytest.mark.parametrize("mode", ["batch", "naive"])
def test_gpu_planted_closing_edge_two_opt_returns_canonical_then_mirrored_array(mode: ThreeOptGPUMode, p: int) -> None:
  """WHAT: the planted closing-edge 2-opt of the CPU test, on the GPU `batch` and `naive` kernels.

  WHY: the kernel must reproduce the same canonical/mirrored split as the documented scan order.

  EXPECTED: `False` returns `[0, 1, ..., n - 1]`; `True` returns `[0, n - 1, ..., 1]`.
  """
  n = _CYCLIC_ONE_ANCHOR
  context = ProblemContext(_circle_problem(n), xp=require_gpu(), seed=1)
  planted = _planted_tour(n, p)
  assert _gpu_pass(planted, context, mode, skip=False) == list(range(n))
  assert _gpu_pass(planted, context, mode, skip=True) == [0, *range(n - 1, 0, -1)]
