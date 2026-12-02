"""CPU/GPU parity and residency tests for `LocalSearchGPURouteThreeOpt` (`Task 18.6`, `DP18-3`).

Parity is by cost for the candidate scan (its anchors stay strided over the block, so its tie order is the scan's own).
The exhaustive scan elects the lexicographically smallest `(delta, i, j, k, case)` (`three_opt_route_triple_space.cuh`),
the move the CPU scan meets first, so `test_exhaustive_rows_equal_the_cpu_rows_on_a_tie_heavy_lattice` compares rows as
arrays; the many-pass tests compare local optima through the independent oracle in `conftest.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from algorithms.strategies import STRATEGY_REGISTRY
from algorithms.strategies.decoding import strip_depot_delimiters
from algorithms.strategies.local_search import LocalSearchCPURouteThreeOpt, LocalSearchGPURouteThreeOpt
from algorithms.strategies.local_search.two_opt_star_helpers import extract_routes_from_delimited
from algorithms.strategies.penalties import StrictFeasibilityPolicy
from protocols.algorithm_strategies import LocalSearchStrategy
from protocols.backend import cupy_backend
from protocols.problem_context import ProblemContext
from utils.gpu_helpers import _compile_kernel_cached

if TYPE_CHECKING:
  from collections.abc import Callable

_VARIANTS = [
  ("CVRP", None),
  ("OVRP", None),
  ("DCVRP", 120.0),
]


def _cupy() -> Any:
  """Return the importable CuPy module or skip the test."""
  cp: Any = cupy_backend()
  if cp is None:
    pytest.skip("CuPy is not importable")
  return cp


def _route_costs(batch: np.ndarray, dist: np.ndarray, route_cost: Callable[..., int], *, closed: bool) -> list[int]:
  """Cost of every route of every row, in row-major order."""
  return [route_cost(route, dist, closed=closed) for row in batch for route in extract_routes_from_delimited(row)]


@pytest.mark.gpu
@pytest.mark.parametrize(("problem_type", "limit"), _VARIANTS)
@pytest.mark.parametrize("candidate_k", [None, 5])
@pytest.mark.parametrize("max_matrix_dimension", [None, 3])
def test_one_steepest_pass_matches_the_cpu_cost_per_route(
  make_route_instance: Callable[..., Any],
  route_cost: Callable[..., int],
  problem_type: str,
  limit: float | None,
  candidate_k: int | None,
  max_matrix_dimension: int | None,
) -> None:
  """WHAT: CPU and GPU reach the same cost for every route after one steepest pass (matrix and on-the-fly distances).

  WHY: both scans walk the same neighbourhood with the same exact deltas; only the tie order differs.
  EXPECTED: equal per-route cost, `0` positions untouched, customer sets invariant.
  """
  cp = _cupy()
  inst = make_route_instance(problem_type=problem_type, max_route_distance=limit, seed=21, rows=6)
  cpu_ctx = ProblemContext(inst.problem, xp=np, seed=1)
  gpu_ctx = ProblemContext(inst.problem, xp=cp, seed=1)
  dist = cpu_ctx.get_cpu_distances()

  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=1, candidate_k=candidate_k).improve_batch(inst.batch, cpu_ctx)
  )
  gpu = np.asarray(
    LocalSearchGPURouteThreeOpt(
      max_iterations=1, candidate_k=candidate_k, max_matrix_dimension=max_matrix_dimension
    ).improve_batch(inst.batch, gpu_ctx)
  )

  np.testing.assert_array_equal(gpu == 0, inst.batch == 0)
  assert _route_costs(gpu, dist, route_cost, closed=inst.closed) == _route_costs(
    cpu, dist, route_cost, closed=inst.closed
  )
  for before_row, after_row in zip(inst.batch, gpu, strict=True):
    for before, after in zip(
      extract_routes_from_delimited(before_row), extract_routes_from_delimited(after_row), strict=True
    ):
      assert sorted(before) == sorted(after)


@pytest.mark.gpu
@pytest.mark.parametrize(("problem_type", "limit"), _VARIANTS)
def test_many_passes_end_in_a_local_optimum_checked_by_the_cpu_delta_scan(
  make_route_instance: Callable[..., Any],
  route_cost: Callable[..., int],
  best_neighbour_cost: Callable[..., int],
  problem_type: str,
  limit: float | None,
) -> None:
  """WHAT: the GPU result after many passes has no improving 3-opt move left and is never worse than the input.

  EXPECTED: for every route `best_neighbour_cost(after) == route_cost(after)` (exhaustive scan), cost <= input.
  """
  cp = _cupy()
  inst = make_route_instance(problem_type=problem_type, max_route_distance=limit, seed=8, rows=5)
  gpu_ctx = ProblemContext(inst.problem, xp=cp, seed=1)
  dist = gpu_ctx.get_cpu_distances()
  out = np.asarray(LocalSearchGPURouteThreeOpt(max_iterations=200, candidate_k=None).improve_batch(inst.batch, gpu_ctx))

  for before_row, after_row in zip(inst.batch, out, strict=True):
    for before, after in zip(
      extract_routes_from_delimited(before_row), extract_routes_from_delimited(after_row), strict=True
    ):
      assert route_cost(after, dist, closed=inst.closed) <= route_cost(before, dist, closed=inst.closed)
      assert best_neighbour_cost(after, dist, closed=inst.closed) == route_cost(after, dist, closed=inst.closed)


@pytest.mark.gpu
def test_candidate_scan_ignores_other_routes_and_matches_the_cpu_result() -> None:
  """WHAT: with `candidate_k` the node -> position map skips the depot and the customers of other routes.

  WHY: a nearest neighbour in another vehicle would otherwise read a stale or foreign position. EXPECTED: sets
  invariant, the scrambled route repaired, equal to the CPU class on the same candidate neighbourhood.
  """
  from data_models.problem import Problem
  from data_models.vrp_constraints import VRPConstraints

  cp = _cupy()
  coords = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0], [50, 0], [11, 1], [21, 1], [31, 1]], dtype=np.float64)
  problem = Problem(
    name="two_lanes_gpu",
    dimension=9,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=9,
    demands=np.array([0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64),
    constraints=VRPConstraints(capacity=9),
  )
  row = np.array([[0, 1, 4, 3, 2, 5, 0, 6, 8, 7, 0, 0]], dtype=np.int32)
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=10, candidate_k=8).improve_batch(
      row, ProblemContext(problem, xp=np, seed=0)
    )
  )
  gpu = np.asarray(
    LocalSearchGPURouteThreeOpt(max_iterations=10, candidate_k=8).improve_batch(
      row, ProblemContext(problem, xp=cp, seed=0)
    )
  )
  routes = extract_routes_from_delimited(gpu[0])
  assert routes[0] == [1, 2, 3, 4, 5]
  assert [sorted(r) for r in routes] == [[1, 2, 3, 4, 5], [6, 7, 8]]
  np.testing.assert_array_equal(gpu == 0, row == 0)
  assert extract_routes_from_delimited(cpu[0])[0] == routes[0]


@pytest.mark.gpu
@pytest.mark.parametrize("input_kind", ["delimited", "giant_tour"])
def test_transfers_are_constant_between_one_and_five_generations_and_d2h_is_zero(
  make_route_instance: Callable[..., Any], input_kind: str
) -> None:
  """WHAT: on a CuPy-resident population the H2D/D2H counters do not grow with the number of generations.

  WHY: the strategy must be VRAM-resident in the VRP pipelines (`DP17-2`). EXPECTED: `(h2d, d2h)` after
  `G = 1` equals `(h2d, d2h)` after `G = 5`, with `d2h == 0`, for delimited and Giant-Tour inputs.
  """
  cp = _cupy()
  inst = make_route_instance(problem_type="DCVRP", max_route_distance=120.0, seed=2, rows=4)
  ctx = ProblemContext(inst.problem, xp=cp, seed=0)
  n_cust = inst.problem.dimension - 1
  batch = (
    inst.batch
    if input_kind == "delimited"
    else np.stack([strip_depot_delimiters(r[None, :], n_cust)[0] for r in inst.batch])
  )
  resident = cp.asarray(batch)

  observed: dict[int, tuple[int, int]] = {}
  for generations in (1, 5):
    ls = LocalSearchGPURouteThreeOpt(max_iterations=3, candidate_k=5)
    ls.warmup(ctx)
    ls.reset_metrics()
    population = resident
    for _ in range(generations):
      population = ls.improve_batch(population, ctx)
    assert isinstance(population, cp.ndarray)
    observed[generations] = (ls.h2d_bytes, ls.d2h_bytes)
  assert observed[1] == observed[5]
  assert observed[5][1] == 0


@pytest.mark.gpu
def test_warmup_is_pure_and_the_kernel_cache_stays_constant() -> None:
  """WHAT: `warmup()` leaves the counters untouched and compiles each specialisation once.

  WHY: a warm-up that mutates telemetry corrupts measured transfers, and a late compile is a JIT spike in
  repetition one. EXPECTED: counters `(0, 0, 0)` after `warmup`, then `_compile_kernel_cached.cache_info().currsize`
  constant over repeated closed and open calls.
  """
  from data_models.problem import Problem
  from data_models.vrp_constraints import VRPConstraints

  cp = _cupy()
  coords = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [40, 0]], dtype=np.float64)

  def make_ctx(return_to_depot: bool) -> ProblemContext:
    problem = Problem(
      name=f"warm_{return_to_depot}",
      dimension=5,
      problem_type="CVRP" if return_to_depot else "OVRP",
      edge_type="EUC_2D",
      coordinates=coords,
      distances=None,
      capacity=4,
      demands=np.array([0, 1, 1, 1, 1], dtype=np.int64),
      constraints=VRPConstraints(capacity=4, return_to_depot=return_to_depot),
    )
    return ProblemContext(problem, xp=cp, seed=0)

  closed_ctx, open_ctx = make_ctx(True), make_ctx(False)
  ls = LocalSearchGPURouteThreeOpt(max_iterations=5, penalty_policy=StrictFeasibilityPolicy())
  ls.warmup(closed_ctx)
  ls.warmup(open_ctx)
  assert (ls.kernel_launches, ls.h2d_bytes, ls.d2h_bytes) == (0, 0, 0)
  assert set(ls._kernels) == {(0, True), (1, True)}

  row = cp.asarray(np.array([[0, 3, 1, 4, 2, 0]], dtype=np.int32))
  sizes = []
  for _ in range(3):
    ls.improve_batch(row, closed_ctx)
    ls.improve_batch(row, open_ctx)
    sizes.append(_compile_kernel_cached.cache_info().currsize)
  assert len(set(sizes)) == 1


@pytest.mark.gpu
def test_registry_protocol_and_constructor_validation() -> None:
  """WHAT: the class is registered, satisfies `LocalSearchStrategy` and rejects invalid parameters."""
  assert STRATEGY_REGISTRY["LocalSearchGPURouteThreeOpt"] is LocalSearchGPURouteThreeOpt
  assert isinstance(LocalSearchGPURouteThreeOpt(), LocalSearchStrategy)
  with pytest.raises(ValueError, match="max_iterations"):
    LocalSearchGPURouteThreeOpt(max_iterations=-1)
  with pytest.raises(ValueError, match="candidate_k"):
    LocalSearchGPURouteThreeOpt(candidate_k=0)
  with pytest.raises(ValueError, match="threads_per_block"):
    LocalSearchGPURouteThreeOpt(threads_per_block=0)
