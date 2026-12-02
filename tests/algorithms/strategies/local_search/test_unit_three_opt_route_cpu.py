"""Unit tests for `LocalSearchCPURouteThreeOpt`, intra-route 3-opt for VRP rows (`Task 18.5`, `DP18-3`).

Oracles are independent of the production deltas: `route_cost` recomputes a route edge by edge and
`best_neighbour_cost` enumerates every reconnection from segment slices (`tests/.../conftest.py`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from algorithms.strategies import STRATEGY_REGISTRY
from algorithms.strategies.decoding import strip_depot_delimiters
from algorithms.strategies.local_search import LocalSearchCPURouteThreeOpt
from algorithms.strategies.local_search.two_opt_star_helpers import (
  extract_routes_from_delimited,
  intra_route_penalized_delta,
  intra_route_two_opt_cpu,
)
from algorithms.strategies.penalties import FixedPenaltyPolicy
from protocols.algorithm_strategies import LocalSearchStrategy
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Callable

_VARIANTS = [
  ("CVRP", None),
  ("OVRP", None),
  ("DCVRP", 120.0),
]


def _split_rows(batch: np.ndarray) -> list[list[list[int]]]:
  """Routes of every row, in row order."""
  return [extract_routes_from_delimited(row) for row in batch]


@pytest.mark.parametrize(("problem_type", "limit"), _VARIANTS)
@pytest.mark.parametrize("candidate_k", [None, 5])
def test_route_sets_loads_and_delimiters_are_invariant_and_cost_never_worse(
  make_route_instance: Callable[..., Any],
  route_cost: Callable[..., int],
  problem_type: str,
  limit: float | None,
  candidate_k: int | None,
) -> None:
  """WHAT: every route keeps its customer set, load and `0` positions; no route gets worse.

  WHY: applied to a whole VRP row, tour 3-opt would move the `0` delimiters and shuffle customers across
  vehicles with no capacity check. EXPECTED: the routes stay in place, only their internal order changes.
  """
  inst = make_route_instance(problem_type=problem_type, max_route_distance=limit, seed=3, rows=5)
  ctx = ProblemContext(inst.problem, xp=np, seed=0)
  dist = ctx.get_cpu_distances()
  demands = ctx.get_cpu_demands()
  assert demands is not None
  out = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=20, candidate_k=candidate_k).improve_batch(inst.batch, ctx)
  )

  assert out.shape == inst.batch.shape
  np.testing.assert_array_equal(out == 0, inst.batch == 0)  # delimiters never move
  for before_row, after_row in zip(inst.batch, out, strict=True):
    for before, after in zip(
      extract_routes_from_delimited(before_row), extract_routes_from_delimited(after_row), strict=True
    ):
      assert sorted(before) == sorted(after)
      assert int(demands[before].sum()) == int(demands[after].sum())
      assert route_cost(after, dist, closed=inst.closed) <= route_cost(before, dist, closed=inst.closed)


@pytest.mark.parametrize(("problem_type", "limit"), _VARIANTS)
def test_one_pass_reaches_the_steepest_neighbour_of_every_route(
  make_route_instance: Callable[..., Any],
  route_cost: Callable[..., int],
  best_neighbour_cost: Callable[..., int],
  problem_type: str,
  limit: float | None,
) -> None:
  """WHAT: after one pass each route costs exactly the cheapest of its 3-opt neighbours (or stays).

  WHY: a scan that misses a case, prices an `OVRP` return edge, or reads the wrong cut would stop short of
  the oracle minimum. EXPECTED: equality route by route, `OVRP` priced without the closing edge.
  """
  inst = make_route_instance(problem_type=problem_type, max_route_distance=limit, seed=11, rows=6)
  ctx = ProblemContext(inst.problem, xp=np, seed=0)
  dist = ctx.get_cpu_distances()
  out = np.asarray(LocalSearchCPURouteThreeOpt(max_iterations=1, candidate_k=None).improve_batch(inst.batch, ctx))

  checked = 0
  for before_row, after_row in zip(inst.batch, out, strict=True):
    for before, after in zip(
      extract_routes_from_delimited(before_row), extract_routes_from_delimited(after_row), strict=True
    ):
      assert route_cost(after, dist, closed=inst.closed) == best_neighbour_cost(before, dist, closed=inst.closed)
      checked += 1
  assert checked >= 6


@pytest.mark.parametrize(("problem_type", "limit"), _VARIANTS)
def test_many_passes_end_in_a_local_optimum(
  make_route_instance: Callable[..., Any],
  route_cost: Callable[..., int],
  best_neighbour_cost: Callable[..., int],
  problem_type: str,
  limit: float | None,
) -> None:
  """WHAT: with enough passes no route has an improving 3-opt neighbour left (exhaustive scan).

  EXPECTED: `best_neighbour_cost(after) == route_cost(after)` for every route.
  """
  inst = make_route_instance(problem_type=problem_type, max_route_distance=limit, seed=5, rows=5)
  ctx = ProblemContext(inst.problem, xp=np, seed=0)
  dist = ctx.get_cpu_distances()
  out = np.asarray(LocalSearchCPURouteThreeOpt(max_iterations=200, candidate_k=None).improve_batch(inst.batch, ctx))
  for row in out:
    for after in extract_routes_from_delimited(row):
      assert best_neighbour_cost(after, dist, closed=inst.closed) == route_cost(after, dist, closed=inst.closed)


def test_ovrp_route_is_priced_without_a_return_edge() -> None:
  """WHAT: an open route is a fixed-start path whose last customer is free, with no closing edge.

  WHY: the depot sits at one end of a line of customers. `[5, 4, 3, 2, 1]` and `[1, 2, 3, 4, 5]` cost the same
  when the return edge is priced (100 each), so a closed-semantics scan would see no improving move; as an open
  path they cost 90 and 50. EXPECTED: one pass reverses the route to `[1, 2, 3, 4, 5]`.
  """
  from data_models.problem import Problem
  from data_models.vrp_constraints import VRPConstraints

  coords = np.array([[50.0 + 10.0 * x, 50.0] for x in range(6)], dtype=np.float64)
  problem = Problem(
    name="ovrp_line",
    dimension=6,
    problem_type="OVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=6,
    demands=np.array([0, 1, 1, 1, 1, 1], dtype=np.int64),
    constraints=VRPConstraints(capacity=6, return_to_depot=False),
  )
  ctx = ProblemContext(problem, xp=np, seed=0)
  row = np.array([0, 5, 4, 3, 2, 1, 0, 0], dtype=np.int32)
  out = np.asarray(LocalSearchCPURouteThreeOpt(max_iterations=1, candidate_k=None).improve(row, ctx))
  assert out.tolist() == [0, 1, 2, 3, 4, 5, 0, 0]


def test_penalty_for_max_route_distance_matches_intra_route_two_opt(
  make_route_instance: Callable[..., Any],
  route_cost: Callable[..., int],
) -> None:
  """WHAT: the `L_max` (`omega_L`) penalty of the 3-opt gate is the 2-opt formula, applied to the same scenario.

  WHY: Task 18.5 requires one shared pricing of limit violations. EXPECTED: (a) `intra_route_penalized_delta`
  equals the difference of penalized route objectives; (b) whenever intra-route 2-opt finds an improving move on a
  route over the limit, the 3-opt pass finds one too and its penalized objective is not worse (the 3-opt
  neighbourhood contains every 2-opt reversal).
  """
  limit = 150.0
  omega = 7.5

  def penalized(dist_value: int) -> float:
    return float(dist_value) + omega * max(0.0, float(dist_value) - limit)

  for cur in (90, 150, 151, 400):
    for delta in (-1, -40, -300):
      expected = penalized(cur + delta) - penalized(cur)
      assert intra_route_penalized_delta(cur, delta, max_route_distance=limit, omega_l=omega) == pytest.approx(expected)
  assert intra_route_penalized_delta(400, -5, max_route_distance=None, omega_l=omega) == -5.0

  inst = make_route_instance(problem_type="DCVRP", max_route_distance=limit, seed=9, rows=6)
  ctx = ProblemContext(inst.problem, xp=np, seed=0)
  dist = ctx.get_cpu_distances()
  three_opt = LocalSearchCPURouteThreeOpt(
    max_iterations=1,
    candidate_k=None,
    penalty_policy=FixedPenaltyPolicy(penalty_capacity=1.0, penalty_distance=omega, penalty_vehicles=1.0),
  )
  out = np.asarray(three_opt.improve_batch(inst.batch, ctx))
  over_limit_routes = 0
  for before_row, after_row in zip(inst.batch, out, strict=True):
    for before, after in zip(
      extract_routes_from_delimited(before_row), extract_routes_from_delimited(after_row), strict=True
    ):
      two_opt = intra_route_two_opt_cpu(
        list(before), dist, return_to_depot=True, max_route_distance=limit, omega_l=omega, max_iterations=1
      )
      cost_before = route_cost(before, dist, closed=True)
      over_limit_routes += cost_before > limit
      if two_opt != list(before):
        assert after != list(before)
      assert penalized(route_cost(after, dist, closed=True)) <= penalized(route_cost(two_opt, dist, closed=True))
  assert over_limit_routes > 0


def test_candidate_scan_keeps_other_routes_out_and_improves_a_reversed_segment() -> None:
  """WHAT: with `candidate_k` the node -> (route, position) map ignores neighbours that sit in another route.

  WHY: a nearest neighbour in another vehicle is a cross-route move, which 3-opt must never make. EXPECTED: the
  two routes keep their customer sets while the scrambled route is repaired from its own candidates.
  """
  from data_models.problem import Problem
  from data_models.vrp_constraints import VRPConstraints

  coords = np.array(
    [[0, 0], [10, 0], [20, 0], [30, 0], [40, 0], [50, 0], [11, 1], [21, 1], [31, 1]],
    dtype=np.float64,
  )
  demands = np.array([0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)
  problem = Problem(
    name="two_lanes",
    dimension=9,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=9,
    demands=demands,
    constraints=VRPConstraints(capacity=9),
  )
  ctx = ProblemContext(problem, xp=np, seed=0)
  row = np.array([0, 1, 4, 3, 2, 5, 0, 6, 8, 7, 0, 0], dtype=np.int32)
  out = np.asarray(LocalSearchCPURouteThreeOpt(max_iterations=10, candidate_k=8).improve(row, ctx))
  routes = extract_routes_from_delimited(out)
  assert [sorted(r) for r in routes] == [[1, 2, 3, 4, 5], [6, 7, 8]]
  assert routes[0] == [1, 2, 3, 4, 5]  # route 2 is collinear with the depot: both orders tie, either is optimal


def test_giant_tour_input_is_decoded_refined_and_stripped(make_route_instance: Callable[..., Any]) -> None:
  """WHAT: a Giant-Tour `(N, n - 1)` batch is split, refined per route and returned as a Giant-Tour.

  EXPECTED: same shape, every row a permutation of the customers, and the delimited result equals the
  stripped delimited refinement of the decoded input.
  """
  inst = make_route_instance(problem_type="CVRP", seed=4, rows=3)
  ctx = ProblemContext(inst.problem, xp=np, seed=0)
  n_cust = inst.problem.dimension - 1
  giant = np.stack([strip_depot_delimiters(row[None, :], n_cust)[0] for row in inst.batch])
  ls = LocalSearchCPURouteThreeOpt(max_iterations=10, candidate_k=None)
  out = np.asarray(ls.improve_batch(giant, ctx))
  assert out.shape == giant.shape
  for row in out:
    assert sorted(row.tolist()) == list(range(1, n_cust + 1))
  decoded = np.asarray(ls._decoder.decode_batch(giant, ctx, return_gpu=False).routes, dtype=np.int32)
  refined = np.asarray(ls.improve_batch(decoded, ctx))
  np.testing.assert_array_equal(out, strip_depot_delimiters(refined, n_cust))


def test_registry_protocol_and_constructor_validation() -> None:
  """WHAT: the class is registered, satisfies `LocalSearchStrategy` and rejects invalid parameters."""
  assert STRATEGY_REGISTRY["LocalSearchCPURouteThreeOpt"] is LocalSearchCPURouteThreeOpt
  assert isinstance(LocalSearchCPURouteThreeOpt(), LocalSearchStrategy)
  with pytest.raises(ValueError, match="max_iterations"):
    LocalSearchCPURouteThreeOpt(max_iterations=-1)
  with pytest.raises(ValueError, match="candidate_k"):
    LocalSearchCPURouteThreeOpt(candidate_k=0)
  with pytest.raises(ValueError, match="split_mode"):
    LocalSearchCPURouteThreeOpt(split_mode="bogus")  # type: ignore[arg-type]  # invalid literal on purpose


@pytest.mark.parametrize("width_pad", [0, 3])
def test_degenerate_routes_and_disabled_search_are_returned_unchanged(
  make_route_instance: Callable[..., Any], width_pad: int
) -> None:
  """WHAT: routes with fewer than two customers, empty rows and `max_iterations=0` pass through untouched."""
  inst = make_route_instance(problem_type="CVRP", seed=1, rows=1)
  ctx = ProblemContext(inst.problem, xp=np, seed=0)
  singletons = np.zeros(ctx.dimension + width_pad + 3, dtype=np.int32)
  singletons[1], singletons[3], singletons[5] = 4, 2, 9
  np.testing.assert_array_equal(LocalSearchCPURouteThreeOpt().improve(singletons, ctx), singletons)
  np.testing.assert_array_equal(
    LocalSearchCPURouteThreeOpt().improve(np.zeros_like(singletons), ctx), np.zeros_like(singletons)
  )
  np.testing.assert_array_equal(
    LocalSearchCPURouteThreeOpt(max_iterations=0).improve(inst.batch[0], ctx), inst.batch[0]
  )
