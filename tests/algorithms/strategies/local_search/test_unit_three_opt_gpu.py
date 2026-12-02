"""CPU/GPU parity and integrity tests for `LocalSearchGPUTourThreeOpt` (`DP18-1`, `DP18-2`).

The CPU twin `LocalSearchCPUTourThreeOpt` is checked against a brute-force oracle in
`test_unit_three_opt_cpu.py`; here the GPU kernels are held to it. `batch` and `naive`
elect the block-wide steepest move, so one pass must land on the CPU `best` cost exactly.
`multi_move` applies several disjoint moves and is only bound by validity and the
steepest-first bound.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from algorithms.strategies.local_search import (
  LocalSearchCPUTourThreeOpt,
  LocalSearchGPUTourThreeOpt,
  LocalSearchGPUTourTwoOpt,
)
from algorithms.strategies.local_search.three_opt import tour_cost
from data_models.problem import Problem
from protocols.algorithm_strategies import LocalSearchStrategy
from protocols.backend import cupy_backend
from protocols.problem_context import ProblemContext
from utils.route_helpers import is_gpu_array

if TYPE_CHECKING:
  from algorithms.strategies.local_search import ThreeOptGPUMode

ALL_MODES: list[ThreeOptGPUMode] = ["batch", "multi_move", "naive"]
GRID_MODES: list[ThreeOptGPUMode] = ["batch", "multi_move"]
EXACT_MODES: list[ThreeOptGPUMode] = ["batch", "naive"]


def _cupy() -> Any:
  """Return the importable CuPy module, skipping when unavailable."""
  cp = cupy_backend()
  if cp is None:
    pytest.skip("CuPy is not importable")
  return cp


def _population(n: int, rows: int, seed: int) -> np.ndarray:
  """Return `rows` deterministic permutations of `0..n-1`."""
  rng = np.random.default_rng(seed)
  return np.stack([rng.permutation(n) for _ in range(rows)]).astype(np.int32)


def _explicit_problem(name: str, distances: np.ndarray, *, has_depot_endpoints: bool = False) -> Problem:
  """Build an `EXPLICIT` `TSP` (cyclic) or `CVRP` (depot-bounded) problem from a matrix."""
  n = int(distances.shape[0])
  demands = np.array([0, *([1] * (n - 1))], dtype=np.int64) if has_depot_endpoints else None
  return Problem(
    name=name,
    dimension=n,
    problem_type="CVRP" if has_depot_endpoints else "TSP",
    edge_type="EXPLICIT",
    coordinates=None,
    distances=distances.astype(np.int32),
    capacity=1000 if has_depot_endpoints else None,
    demands=demands,
  )


def _symmetric(n: int, seed: int) -> np.ndarray:
  """Return a random symmetric `int32` matrix with zero diagonal."""
  upper = np.triu(np.random.default_rng(seed).integers(1, 300, size=(n, n)), k=1)
  return (upper + upper.T).astype(np.int32)


def _euclidean_problem(n: int, seed: int) -> Problem:
  """Build a coordinate-only `EUC_2D` problem."""
  coords = np.random.default_rng(seed).integers(0, 5_000, size=(n, 2)).astype(np.float64)
  return Problem(
    name=f"euc_{n}",
    dimension=n,
    problem_type="TSP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=None,
    demands=None,
  )


def _trap_problem() -> tuple[Problem, np.ndarray]:
  """Return a 6-city instance that is 2-opt optimal but 3-opt improvable (`33 -> 21`).

  Kept edges `(1,2), (3,4), (5,0)` cost 1, broken edges `(0,1), (2,3), (4,5)` cost 10, the
  case-5 edges `(0,3), (1,4), (2,5)` cost 6 and every other chord 100, so every 2-opt move
  has `delta >= +1` while the segment swap `[0, 3, 4, 1, 2, 5]` has `delta = -12`.
  """
  d = np.full((6, 6), 100, dtype=np.int32)
  np.fill_diagonal(d, 0)
  for u, v, w in ((1, 2, 1), (3, 4, 1), (5, 0, 1), (0, 1, 10), (2, 3, 10), (4, 5, 10), (0, 3, 6), (1, 4, 6), (2, 5, 6)):
    d[u, v] = d[v, u] = w
  return _explicit_problem("trap6", d), np.arange(6, dtype=np.int32)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_constructor_validation_and_protocol_conformance(mode: ThreeOptGPUMode) -> None:
  """WHAT: GPU 3-opt construction for every mode, plus its argument checks.

  WHY: a typo in `mode` must fail at config time, not after a kernel launch.

  EXPECTED: a `LocalSearchStrategy` instance; `ValueError` naming each invalid argument.
  """
  strategy = LocalSearchGPUTourThreeOpt(max_iterations=5, mode=mode, candidate_k=20)
  assert isinstance(strategy, LocalSearchStrategy)
  assert strategy.mode == mode

  with pytest.raises(ValueError, match="Invalid 3-opt GPU mode"):
    LocalSearchGPUTourThreeOpt(mode="steepest")  # type: ignore[arg-type]  # deliberately outside the Literal
  with pytest.raises(ValueError, match="max_iterations"):
    LocalSearchGPUTourThreeOpt(max_iterations=-1, mode=mode)
  with pytest.raises(ValueError, match="threads_per_block"):
    LocalSearchGPUTourThreeOpt(threads_per_block=0, mode=mode)
  with pytest.raises(ValueError, match="max_shared_tour_cities"):
    LocalSearchGPUTourThreeOpt(max_shared_tour_cities=-1, mode=mode)
  with pytest.raises(ValueError, match="inner_candidate_k"):
    LocalSearchGPUTourThreeOpt(inner_candidate_k=-2, mode=mode)


@pytest.mark.gpu
@pytest.mark.parametrize("fixture", ["burma14_problem", "berlin52_problem"])
@pytest.mark.parametrize("candidate_k", [None, 5])
@pytest.mark.parametrize("mode", ALL_MODES)
def test_one_pass_matches_cpu_steepest_cost_on_fixtures(
  request: pytest.FixtureRequest, fixture: str, candidate_k: int | None, mode: ThreeOptGPUMode
) -> None:
  """WHAT: one GPU pass over 8 random `burma14` / `berlin52` tours versus CPU `best`.

  WHY: `batch` and `naive` elect the block minimum, which is the CPU steepest delta over the
  same neighbourhood (exhaustive or the `candidate_k` lists), so any divergence is a kernel
  defect. `multi_move` applies the steepest move first plus disjoint ones, never fewer.

  EXPECTED: costs equal the CPU `best` cost (`batch`/`naive`) or are no worse (`multi_move`);
  every row stays a permutation.
  """
  problem: Problem = request.getfixturevalue(fixture)
  context = ProblemContext(problem, xp=_cupy(), seed=1)
  matrix = context.get_cpu_distances()
  tours = _population(problem.dimension, 8, seed=123)

  gpu = np.asarray(
    LocalSearchGPUTourThreeOpt(max_iterations=1, mode=mode, candidate_k=candidate_k).improve_batch(tours, context)
  )
  cpu = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1, candidate_k=candidate_k).improve_batch(tours, context))

  for raw, got, ref in zip(tours, gpu, cpu, strict=True):
    assert sorted(got.tolist()) == list(range(problem.dimension))
    if mode in EXACT_MODES:
      assert tour_cost(got, matrix) == tour_cost(ref, matrix)
    else:
      assert tour_cost(got, matrix) <= tour_cost(ref, matrix) <= tour_cost(raw, matrix)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ALL_MODES)
def test_depot_bounded_routes_keep_depots_and_match_cpu(mode: ThreeOptGPUMode) -> None:
  """WHAT: depot-bounded `[0, c1..c8, 0]` routes on a `CVRP` matrix, one pass.

  WHY: depot-bounded topology removes the wrap-around edge and fixes both endpoints; the kernel
  must use `k_max = n - 2` and the context topology, not a guess from route values.

  EXPECTED: both depots stay, the interior is a permutation, and `batch`/`naive` equal the CPU
  cost exactly (`multi_move`: no worse).
  """
  matrix = _symmetric(9, 29)
  context = ProblemContext(_explicit_problem("depot9", matrix, has_depot_endpoints=True), xp=_cupy(), seed=2)
  rng = np.random.default_rng(31)
  routes = np.stack([[0, *rng.permutation(np.arange(1, 9)), 0] for _ in range(6)]).astype(np.int32)

  gpu = np.asarray(LocalSearchGPUTourThreeOpt(max_iterations=1, mode=mode).improve_batch(routes, context))
  cpu = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1).improve_batch(routes, context))

  for got, ref in zip(gpu, cpu, strict=True):
    assert int(got[0]) == 0 and int(got[-1]) == 0
    assert sorted(got[1:-1].tolist()) == list(range(1, 9))
    if mode in EXACT_MODES:
      assert tour_cost(got, matrix, has_depot_endpoints=True) == tour_cost(ref, matrix, has_depot_endpoints=True)
    else:
      assert tour_cost(got, matrix, has_depot_endpoints=True) <= tour_cost(ref, matrix, has_depot_endpoints=True)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ALL_MODES)
def test_sparse_cvrp_sub_route_with_candidate_request_matches_cpu(mode: ThreeOptGPUMode) -> None:
  """WHAT: `[0, 5, 12, 19, 8, 0]` (max id 19, six stops) on a `(20, 20)` matrix with `candidate_k=4`.

  WHY: the kernel must index the matrix by node id with `dist_stride = 20 != n`, and candidate
  mode must stay off for depot-bounded routes (`BUG-19`, `BUG-107`).

  EXPECTED: depots fixed, multiset preserved, cost equal to the CPU exhaustive pass.
  """
  matrix = _symmetric(20, 11)
  context = ProblemContext(_explicit_problem("sparse20", matrix, has_depot_endpoints=True), xp=_cupy(), seed=1)
  route = np.array([0, 5, 12, 19, 8, 0], dtype=np.int32)

  got = np.asarray(LocalSearchGPUTourThreeOpt(max_iterations=1, mode=mode, candidate_k=4).improve(route, context))
  ref = LocalSearchCPUTourThreeOpt(max_iterations=1).improve(route, context)

  assert got[0] == 0 and got[-1] == 0
  assert sorted(got.tolist()) == sorted(route.tolist())
  assert tour_cost(got, matrix, has_depot_endpoints=True) == tour_cost(ref, matrix, has_depot_endpoints=True)


@pytest.mark.gpu
@pytest.mark.parametrize("candidate_k", [None, 2, 5])
@pytest.mark.parametrize("mode", ALL_MODES)
def test_pure_three_opt_move_escapes_a_two_opt_optimum(mode: ThreeOptGPUMode, candidate_k: int | None) -> None:
  """WHAT: the 6-city trap on which 2-opt stalls at cost 33.

  WHY: only the segment-swap reconnection (case 5) reaches cost 21, so this separates a real
  3-opt kernel from a 2-opt in disguise, in exhaustive and candidate mode alike.

  EXPECTED: GPU 2-opt leaves cost 33, GPU 3-opt reaches 21 and matches the CPU twin.
  """
  cp = _cupy()
  problem, tour = _trap_problem()
  matrix = problem.distances
  assert matrix is not None
  assert tour_cost(tour, matrix) == 33

  two_opt_mode = "batch" if mode == "naive" else mode
  after_2opt = np.asarray(
    LocalSearchGPUTourTwoOpt(mode=two_opt_mode, max_iterations=10, candidate_k=candidate_k).improve(
      tour, ProblemContext(problem, xp=cp, seed=42)
    )
  )
  assert tour_cost(after_2opt, matrix) == 33

  context = ProblemContext(problem, xp=cp, seed=42)
  after_3opt = np.asarray(
    LocalSearchGPUTourThreeOpt(max_iterations=5, mode=mode, candidate_k=candidate_k).improve(tour, context)
  )
  cpu = LocalSearchCPUTourThreeOpt(max_iterations=5, candidate_k=candidate_k).improve(tour, context)
  assert sorted(after_3opt.tolist()) == list(range(6))
  assert tour_cost(after_3opt, matrix) == 21 == tour_cost(cpu, matrix)


@pytest.mark.gpu
@pytest.mark.parametrize("candidate_k", [None, 12])
@pytest.mark.parametrize("mode", ALL_MODES)
def test_costs_never_increase_across_passes(mode: ThreeOptGPUMode, candidate_k: int | None) -> None:
  """WHAT: five successive one-pass calls on 6 random `n = 30` Euclidean tours.

  WHY: each applied move has a strictly negative delta, so cost is monotone non-increasing;
  an overlapping move in `multi_move` would break that.

  EXPECTED: every pass keeps permutations intact and never raises a tour's cost; the total drops.
  """
  context = ProblemContext(_euclidean_problem(30, 42), xp=_cupy(), seed=42)
  matrix = context.get_cpu_distances()
  current = _population(30, 6, seed=99)
  start_total = sum(tour_cost(t, matrix) for t in current)
  previous = [tour_cost(t, matrix) for t in current]

  strategy = LocalSearchGPUTourThreeOpt(max_iterations=1, mode=mode, candidate_k=candidate_k)
  for _ in range(5):
    current = np.asarray(strategy.improve_batch(current, context))
    costs = [tour_cost(t, matrix) for t in current]
    for tour, before, after in zip(current, previous, costs, strict=True):
      assert sorted(tour.tolist()) == list(range(30))
      assert after <= before
    previous = costs

  assert sum(previous) < start_total


@pytest.mark.gpu
@pytest.mark.parametrize("candidate_k", [None, 15])
@pytest.mark.parametrize("mode", GRID_MODES)
def test_coordinate_and_global_tour_paths_match_dense_shared_memory(
  mode: ThreeOptGPUMode, candidate_k: int | None
) -> None:
  """WHAT: on-the-fly coordinates and the global-memory tour path versus dense + shared memory.

  WHY: the three residency models share one scan; the global path edits through
  `two_opt_reverse_segment` with an empty tile window, and the coordinate path replaces
  matrix loads with `gpu_pairwise_distance`.

  EXPECTED: all three outputs are bit-identical.
  """
  cp = _cupy()
  problem = _euclidean_problem(28, 77)
  tours = _population(28, 4, seed=88)

  dense_ctx = ProblemContext(problem, xp=cp, seed=1)
  dense = np.asarray(
    LocalSearchGPUTourThreeOpt(max_iterations=3, mode=mode, candidate_k=candidate_k).improve_batch(tours, dense_ctx)
  )

  coords_strategy = LocalSearchGPUTourThreeOpt(
    max_iterations=3, mode=mode, candidate_k=candidate_k, max_matrix_dimension=5
  )
  coords = np.asarray(coords_strategy.improve_batch(tours, ProblemContext(problem, xp=cp, seed=1)))
  assert coords_strategy._operands.distances is None
  assert coords_strategy._operands.coords is not None
  np.testing.assert_array_equal(dense, coords)

  global_strategy = LocalSearchGPUTourThreeOpt(
    max_iterations=3, mode=mode, candidate_k=candidate_k, max_shared_tour_cities=4
  )
  np.testing.assert_array_equal(dense, np.asarray(global_strategy.improve_batch(tours, dense_ctx)))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ALL_MODES)
def test_warmup_residency_telemetry_and_short_tour_noop(mode: ThreeOptGPUMode) -> None:
  """WHAT: `warmup`, a VRAM-resident population, transfer counters and degenerate inputs.

  WHY: grid modes must stay in VRAM with zero PCIe traffic (`BUG-15`); `naive` is the
  transfer baseline with one launch per tour and pass; `n < 4` and `max_iterations=0` must
  return a copy untouched.

  EXPECTED: device output; grid modes `h2d == d2h == 0` and 3 launches; `naive` transfers and
  `4 * 3` launches; short tours and `max_iterations=0` return equal, distinct arrays.
  """
  cp = _cupy()
  n = 24
  context = ProblemContext(_euclidean_problem(n, 5), xp=cp, seed=5)
  strategy = LocalSearchGPUTourThreeOpt(max_iterations=3, mode=mode, candidate_k=10)

  strategy.warmup(context)
  strategy.warmup(context)
  strategy.reset_metrics()
  assert (strategy.h2d_bytes, strategy.d2h_bytes, strategy.kernel_launches) == (0, 0, 0)

  out = strategy.improve_batch(cp.asarray(_population(n, 4, seed=6), dtype=cp.int32), context)
  assert is_gpu_array(out) and out.dtype == cp.int32
  if mode == "naive":
    assert strategy.h2d_bytes > 0 and strategy.d2h_bytes > 0
    assert strategy.kernel_launches == 4 * 3
  else:
    assert strategy.h2d_bytes == 0 and strategy.d2h_bytes == 0
    assert strategy.kernel_launches == 3

  short = np.array([0, 2, 1], dtype=np.int32)
  short_out = strategy.improve(short, context)
  assert short_out is not short
  np.testing.assert_array_equal(short_out, short)

  tour = np.arange(n, dtype=np.int32)
  disabled = LocalSearchGPUTourThreeOpt(max_iterations=0, mode=mode, candidate_k=10).improve(tour, context)
  assert disabled is not tour
  np.testing.assert_array_equal(disabled, tour)


@pytest.mark.gpu
def test_open_path_matches_cpu_open_path_cost(burma14_problem: Problem) -> None:
  """WHAT: burma14 with `return_to_depot=False` (open path, free start), `batch` mode, one pass.

  WHY: since Task 18.12 the kernels run the virtual-edge specialisation instead of rejecting the
  topology (oracle tests: `test_unit_three_opt_open_path.py`).

  EXPECTED: a permutation whose open-path cost equals the CPU twin's.
  """
  context = ProblemContext(burma14_problem.with_constraints(return_to_depot=False), xp=_cupy(), seed=1)
  start = np.arange(burma14_problem.dimension, dtype=np.int32)
  matrix = context.get_cpu_distances().astype(np.int64)
  gpu = np.asarray(LocalSearchGPUTourThreeOpt(max_iterations=1, mode="batch").improve(start, context))
  cpu = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1).improve(start, context))
  assert sorted(gpu.tolist()) == start.tolist()
  assert tour_cost(gpu, matrix, has_depot_endpoints=True) == tour_cost(cpu, matrix, has_depot_endpoints=True)
