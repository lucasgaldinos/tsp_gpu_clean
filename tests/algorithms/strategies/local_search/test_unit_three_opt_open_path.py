"""Open paths in the 3-opt `Tour` classes through the virtual-edge formulation (`DP18-8`).

The oracle is the virtual-city reduction of `analysis-3opt.md` section 8.2: add one city at
distance 0 from every city, enumerate every cut triple and reconnection of the resulting cycle
as explicit segment arrangements, and recompute the full cycle cost from the matrix. It shares
no delta formula and no apply helper with the code under test. A free start allows every cut;
a fixed start never cuts the edge between the virtual city and `tour[0]`.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPUTourThreeOpt, LocalSearchGPUTourThreeOpt
from algorithms.strategies.local_search.three_opt import apply_three_opt_case, three_opt_topology, tour_cost
from data_models.problem import Problem
from protocols.backend import cupy_backend
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Iterator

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

SIZES: list[int] = [6, 7, 9, 11, 14]
STARTS: list[str] = ["free", "fixed"]
GPU_MODES: list[ThreeOptGPUMode] = ["batch", "naive", "multi_move"]


def _cupy() -> Any:
  """Return the importable CuPy module, skipping when unavailable."""
  cp = cupy_backend()
  if cp is None:
    pytest.skip("CuPy is not importable")
  return cp


def _symmetric_matrix(n: int, seed: int) -> np.ndarray:
  """Return a random symmetric `int32` matrix with zero diagonal (no triangle inequality)."""
  rng = np.random.default_rng(seed)
  upper = np.triu(rng.integers(1, 60, size=(n, n)), k=1)
  return (upper + upper.T).astype(np.int32)


def _open_context(matrix: np.ndarray, start: str, *, xp: Any) -> ProblemContext:
  """Build a context whose topology is an open path with a free (`TSP`) or fixed (`CVRP`) start.

  An open `TSP` path has both ends free; an open `CVRP`/`OVRP` route starts at the depot, so
  `resolve_route_topology` reports `fixed_start=True` for it.
  """
  n = int(matrix.shape[0])
  if start == "free":
    problem = Problem(
      name="open_free", dimension=n, problem_type="TSP", edge_type="EXPLICIT", coordinates=None, distances=matrix
    )
  else:
    demands = np.ones(n, dtype=np.int64)
    demands[0] = 0
    problem = Problem(
      name="open_fixed",
      dimension=n,
      problem_type="CVRP",
      edge_type="EXPLICIT",
      coordinates=None,
      distances=matrix,
      capacity=1000,
      demands=demands,
    )
  return ProblemContext(problem.with_constraints(return_to_depot=False), xp=xp, seed=1)


def _path_cost(path: list[int], matrix: np.ndarray) -> int:
  """Recompute the open path cost edge by edge."""
  return sum(int(matrix[a, b]) for a, b in itertools.pairwise(path))


def _virtual_city_cost(cycle: list[int], matrix: np.ndarray, virtual: int) -> int:
  """Recompute the cycle cost with `virtual` at distance 0 from every city."""
  total = 0
  for a, b in zip(cycle, cycle[1:] + cycle[:1], strict=True):
    if a != virtual and b != virtual:
      total += int(matrix[a, b])
  return total


def _virtual_city_best_delta(path: list[int], matrix: np.ndarray, *, fixed_start: bool) -> int:
  """Return the best (most negative) path-cost change over every move of the virtual-city cycle."""
  virtual = len(path)
  cycle = [virtual, *path]
  base = _virtual_city_cost(cycle, matrix, virtual)
  first_anchor = 1 if fixed_start else 0
  best = 0
  for i, j, k in itertools.combinations(range(len(cycle)), 3):
    if i < first_anchor:
      continue
    s1, s2 = cycle[i + 1 : j + 1], cycle[j + 1 : k + 1]
    for rev1, rev2, swap in _ARRANGEMENTS.values():
      first = s1[::-1] if rev1 else s1
      second = s2[::-1] if rev2 else s2
      body = second + first if swap else first + second
      best = min(best, _virtual_city_cost(cycle[: i + 1] + body + cycle[k + 1 :], matrix, virtual) - base)
  # Case 1 is the 2-opt sentinel `j == k`: S2 is empty, so `S1' S2` covers it through `k = j + 1`.
  return best


def _random_path(n: int, seed: int) -> list[int]:
  """Return a random permutation of `0..n-1`."""
  return [int(v) for v in np.random.default_rng(500 + seed).permutation(n)]


def test_topology_helper_distinguishes_free_and_fixed_start() -> None:
  """WHAT: `three_opt_topology` on an open `TSP` and an open `CVRP` context, plus both closed layouts.

  WHY: the free start adds the anchor `i = -1`; picking the wrong variant changes the neighbourhood.

  EXPECTED: `open_free_start`, `open_fixed_start`, `cycle` and `depot_route`.
  """
  matrix = _symmetric_matrix(6, 1)
  assert three_opt_topology(_open_context(matrix, "free", xp=np)) == "open_free_start"
  assert three_opt_topology(_open_context(matrix, "fixed", xp=np)) == "open_fixed_start"
  closed = _open_context(matrix, "free", xp=np)
  closed.problem = closed.problem.with_constraints(return_to_depot=True)
  assert three_opt_topology(closed) == "cycle"


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("n", SIZES)
def test_every_cpu_pass_matches_the_virtual_city_oracle(n: int, start: str) -> None:
  """WHAT: up to four `best` passes on open paths, the pass delta versus the virtual-city oracle.

  WHY: a wrong virtual-edge distance (`f`, `a` or `d_ab`), a missing anchor `i = -1` or a missing
  `k = n - 1` changes the best delta; the oracle recomputes full costs from the matrix.

  EXPECTED: on every pass the cost change equals the oracle's best delta; a fixed start keeps
  `tour[0]`; the result stays a permutation.
  """
  fixed = start == "fixed"
  for seed in range(8):
    matrix = _symmetric_matrix(n, 10 * n + seed)
    context = _open_context(matrix, start, xp=np)
    path = _random_path(n, seed)
    for _ in range(4):
      expected = _virtual_city_best_delta(path, matrix, fixed_start=fixed)
      improved = [
        int(v)
        for v in LocalSearchCPUTourThreeOpt(max_iterations=1, mode="best").improve(
          np.asarray(path, dtype=np.int32), context
        )
      ]
      assert sorted(improved) == list(range(n))
      assert _path_cost(improved, matrix) - _path_cost(path, matrix) == expected, f"n={n} seed={seed}"
      if fixed:
        assert improved[0] == path[0]
      path = improved


@pytest.mark.parametrize("start", STARTS)
def test_cpu_multi_move_pass_is_no_worse_than_the_steepest_move(start: str) -> None:
  """WHAT: one `multi_move` pass on open paths versus the oracle's steepest delta.

  WHY: the greedy disjoint set starts from the steepest move, whose span must stay independent of
  the others around the virtual edge (anchor `-1` and `k = n - 1`).

  EXPECTED: the path stays a permutation, `tour[0]` is kept for a fixed start, and the cost change is
  at most the best single-move delta.
  """
  fixed = start == "fixed"
  for seed in range(12):
    matrix = _symmetric_matrix(12, 300 + seed)
    context = _open_context(matrix, start, xp=np)
    path = _random_path(12, seed)
    improved = [
      int(v)
      for v in LocalSearchCPUTourThreeOpt(max_iterations=1, mode="multi_move").improve(
        np.asarray(path, dtype=np.int32), context
      )
    ]
    assert sorted(improved) == list(range(12))
    assert not fixed or improved[0] == path[0]
    assert _path_cost(improved, matrix) - _path_cost(path, matrix) <= _virtual_city_best_delta(
      path, matrix, fixed_start=fixed
    )


def _line_problem_matrix() -> np.ndarray:
  """Return the distances of five cities on a line, `A..E` at `x = 0..4`."""
  x = np.arange(5)
  return np.abs(x[:, None] - x[None, :]).astype(np.int32)


@pytest.mark.parametrize(("start", "expected"), [("free", 4), ("fixed", 5)])
def test_line_example_cpu_reaches_the_open_optimum(start: str, expected: int) -> None:
  """WHAT: the five-city line `A..E` from `analysis-3opt.md` section 8.1, started at the path `BCDEA`.

  WHY: the cyclic search stops at the path cost 7 (cycle cost 8, the minimum on a line); the open
  search must go beyond it.

  EXPECTED: 7 before; 4 with a free start (`EDCBA`); 5 with the start fixed at `B` (`BACDE`).
  """
  matrix = _line_problem_matrix()
  context = _open_context(matrix, start, xp=np)
  start_path = np.array([1, 2, 3, 4, 0], dtype=np.int32)
  assert _path_cost(start_path.tolist(), matrix) == 7
  final = LocalSearchCPUTourThreeOpt(max_iterations=50, mode="best").improve(start_path, context)
  assert _path_cost([int(v) for v in final], matrix) == expected
  if start == "fixed":
    assert int(final[0]) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("n", SIZES)
def test_every_gpu_pass_matches_the_oracle_and_the_cpu(n: int, start: str, mode: ThreeOptGPUMode) -> None:
  """WHAT: up to four passes on open paths in each GPU kernel family, versus the oracle and the CPU.

  WHY: the kernels carry the virtual edge as a compile-time specialisation; a wrong anchor range,
  edge cost or `f` distance would change the elected delta.

  EXPECTED: `batch`/`naive` realise the oracle's best delta exactly (same cost as the CPU pass);
  `multi_move` is no worse; a fixed start keeps `tour[0]`; the result stays a permutation.
  """
  cp = _cupy()
  fixed = start == "fixed"
  for seed in range(4):
    matrix = _symmetric_matrix(n, 10 * n + seed)
    gpu_context = _open_context(matrix, start, xp=cp)
    path = _random_path(n, seed)
    for _ in range(3):
      expected = _virtual_city_best_delta(path, matrix, fixed_start=fixed)
      improved = [
        int(v)
        for v in np.asarray(
          LocalSearchGPUTourThreeOpt(max_iterations=1, mode=mode).improve(np.asarray(path, dtype=np.int32), gpu_context)
        )
      ]
      assert sorted(improved) == list(range(n))
      assert not fixed or improved[0] == path[0]
      change = _path_cost(improved, matrix) - _path_cost(path, matrix)
      if mode == "multi_move":
        assert change <= expected, f"n={n} seed={seed}"
      else:
        assert change == expected, f"n={n} seed={seed}"
      path = improved


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize(("start", "expected"), [("free", 4), ("fixed", 5)])
def test_line_example_gpu_reaches_the_open_optimum(start: str, expected: int, mode: ThreeOptGPUMode) -> None:
  """WHAT: the five-city line started at `BCDEA` on every GPU kernel family.

  WHY: GPU and CPU must agree on the A-E values of `analysis-3opt.md` section 8.1.

  EXPECTED: path cost 4 with a free start and 5 with the start fixed at `B`.
  """
  matrix = _line_problem_matrix()
  context = _open_context(matrix, start, xp=_cupy())
  final = LocalSearchGPUTourThreeOpt(max_iterations=50, mode=mode).improve(
    np.array([1, 2, 3, 4, 0], dtype=np.int32), context
  )
  assert _path_cost([int(v) for v in np.asarray(final)], matrix) == expected


@pytest.mark.parametrize("start", STARTS)
def test_candidate_mode_falls_back_to_the_exhaustive_scan_on_open_paths_cpu(start: str) -> None:
  """WHAT: `candidate_k=4` on an open path, CPU.

  WHY: `candidate_lists_admissible` is False for non-cyclic topologies, so the neighbour-list scan
  (which models the wrap-around edge) must not run; the exhaustive scan replaces it.

  EXPECTED: no error and the very same arrays as `candidate_k=None`.
  """
  matrix = _symmetric_matrix(12, 77)
  context = _open_context(matrix, start, xp=np)
  population = np.stack([_random_path(12, seed) for seed in range(5)]).astype(np.int32)
  plain = LocalSearchCPUTourThreeOpt(max_iterations=3).improve_batch(population, context)
  pruned = LocalSearchCPUTourThreeOpt(max_iterations=3, candidate_k=4).improve_batch(population, context)
  np.testing.assert_array_equal(np.asarray(pruned), np.asarray(plain))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize("start", STARTS)
def test_candidate_mode_falls_back_to_the_exhaustive_scan_on_open_paths_gpu(start: str, mode: ThreeOptGPUMode) -> None:
  """WHAT: `candidate_k=4` on an open path, every GPU kernel family.

  WHY: same fallback as the CPU; the kernels must receive no candidate table on open paths.

  EXPECTED: no error and the very same arrays as `candidate_k=None`.
  """
  matrix = _symmetric_matrix(12, 77)
  context = _open_context(matrix, start, xp=_cupy())
  population = np.stack([_random_path(12, seed) for seed in range(5)]).astype(np.int32)
  plain = LocalSearchGPUTourThreeOpt(max_iterations=3, mode=mode).improve_batch(population, context)
  pruned = LocalSearchGPUTourThreeOpt(max_iterations=3, mode=mode, candidate_k=4).improve_batch(population, context)
  np.testing.assert_array_equal(np.asarray(pruned), np.asarray(plain))


def _open_scan_order(n: int, start: str, *, drop: tuple[int, ...] = ()) -> Iterator[tuple[int, int, int, int]]:
  """Yield `(i, j, k, case)` of the open-path scan (virtual edge `(n - 1, 0)`), minus the cases in `drop`."""
  first = -1 if start == "free" else 0
  for i in range(first, n - 2):
    for j in range(i + 1, n - 1):
      if 1 not in drop and j > i + 1:
        yield i, j, j, 1
      for k in range(j + 1, n):
        if 2 not in drop and k > j + 1:
          yield i, j, k, 2
        if 3 not in drop and not (start == "free" and i == -1 and k == n - 1):
          yield i, j, k, 3
        yield from ((i, j, k, case) for case in (4, 5, 6, 7))


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("n", [12, 15, 18, 20])
def test_skipping_cases_2_and_3_reaches_the_same_arrays_on_open_paths(n: int, start: str) -> None:
  """WHAT: the set of arrays reachable in one pass, with and without the per-triple cases 2 and 3.

  WHY: `skip_redundant_two_opt_cases` is only a pure speed-up if it removes no array. The proof of
  `analysis-3opt.md` section 4.5 covers cycles; this enumerates the free and the fixed start.

  EXPECTED: identical sets for `n` in 12..20 (a different set would make the flag change the best delta).
  """
  identity = np.arange(n, dtype=np.int32)
  full = {apply_three_opt_case(identity, *move).tobytes() for move in _open_scan_order(n, start)}
  skipped = {apply_three_opt_case(identity, *move).tobytes() for move in _open_scan_order(n, start, drop=(2, 3))}
  assert skipped == full


@pytest.mark.parametrize("start", STARTS)
def test_skip_flag_keeps_the_best_delta_on_open_paths(start: str) -> None:
  """WHAT: one CPU pass with `skip_redundant_two_opt_cases=True` versus the virtual-city oracle.

  WHY: the flag must not change the pass cost on an open path.

  EXPECTED: the cost change equals the oracle's best delta.
  """
  fixed = start == "fixed"
  for seed in range(10):
    matrix = _symmetric_matrix(10, 900 + seed)
    context = _open_context(matrix, start, xp=np)
    path = _random_path(10, seed)
    improved = LocalSearchCPUTourThreeOpt(max_iterations=1, skip_redundant_two_opt_cases=True).improve(
      np.asarray(path, dtype=np.int32), context
    )
    change = _path_cost([int(v) for v in improved], matrix) - _path_cost(path, matrix)
    assert change == _virtual_city_best_delta(path, matrix, fixed_start=fixed), f"seed={seed}"


def test_tour_cost_helper_prices_an_open_path_without_the_wrap_around_edge() -> None:
  """WHAT: `tour_cost(..., has_depot_endpoints=True)` on the line path `BCDEA`.

  WHY: the open tests recompute path costs; the production helper must agree with the oracle.

  EXPECTED: 7, not the cycle cost 8.
  """
  matrix = _line_problem_matrix()
  path = np.array([1, 2, 3, 4, 0], dtype=np.int32)
  assert tour_cost(path, matrix, has_depot_endpoints=True) == 7
  assert tour_cost(path, matrix) == 8
