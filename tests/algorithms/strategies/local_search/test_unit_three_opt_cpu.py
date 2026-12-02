"""Unit tests for `LocalSearchCPUTourThreeOpt` against an independent brute-force oracle (`DP18-2`).

The oracle never calls the strategy's delta or apply helpers. It builds every reconnection
as an explicit segment arrangement (`a S1' S2 f`, ...) and recomputes the full tour cost
from the distance matrix, so a wrong delta formula, a missing reconnection case or a wrong
cut range changes the compared cost.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPUTourThreeOpt
from algorithms.strategies.local_search.three_opt import three_opt_delta, tour_cost
from data_models.problem import Problem
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from algorithms.strategies.local_search import ThreeOptCPUMode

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


def _symmetric_matrix(n: int, seed: int) -> np.ndarray:
  """Return a random symmetric `int32` matrix with zero diagonal (no triangle inequality)."""
  rng = np.random.default_rng(seed)
  upper = np.triu(rng.integers(1, 60, size=(n, n)), k=1)
  return (upper + upper.T).astype(np.int32)


def _explicit_problem(name: str, distances: np.ndarray, *, has_depot_endpoints: bool) -> Problem:
  """Build an `EXPLICIT` problem: `TSP` (cyclic tours) or `CVRP` (depot-bounded routes)."""
  n = distances.shape[0]
  if not has_depot_endpoints:
    return Problem(
      name=name, dimension=n, problem_type="TSP", edge_type="EXPLICIT", coordinates=None, distances=distances
    )
  demands = np.ones(n, dtype=np.int64)
  demands[0] = 0
  return Problem(
    name=name,
    dimension=n,
    problem_type="CVRP",
    edge_type="EXPLICIT",
    coordinates=None,
    distances=distances,
    capacity=1000,
    demands=demands,
  )


def _oracle_cost(route: list[int], matrix: np.ndarray, *, has_depot_endpoints: bool) -> int:
  """Recompute cost edge by edge: cyclic wrap-around, or open sequence for depot-bounded routes."""
  last = len(route) - 1 if has_depot_endpoints else len(route)
  return sum(int(matrix[route[k], route[(k + 1) % len(route)]]) for k in range(last))


def _oracle_best(route: list[int], matrix: np.ndarray, *, has_depot_endpoints: bool) -> tuple[int, int]:
  """Return `(best_delta, case)` over every cut triple and case, via explicit rearrangement."""
  n = len(route)
  k_max = n - 2 if has_depot_endpoints else n - 1
  base = _oracle_cost(route, matrix, has_depot_endpoints=has_depot_endpoints)
  best = (0, 0)
  for i, j, k in itertools.combinations(range(k_max + 1), 3):
    s1, s2 = route[i + 1 : j + 1], route[j + 1 : k + 1]
    for case, (rev1, rev2, swap) in _ARRANGEMENTS.items():
      first = s1[::-1] if rev1 else s1
      second = s2[::-1] if rev2 else s2
      body = second + first if swap else first + second
      delta = (
        _oracle_cost(route[: i + 1] + body + route[k + 1 :], matrix, has_depot_endpoints=has_depot_endpoints) - base
      )
      if delta < best[0]:
        best = (delta, case)
  return best


def _random_route(n: int, seed: int, *, has_depot_endpoints: bool) -> list[int]:
  """Return a random cyclic permutation of `0..n-1`, or a depot-bounded `[0, ..., 0]` route."""
  rng = np.random.default_rng(1000 + seed)
  if has_depot_endpoints:
    return [0, *(int(v) for v in rng.permutation(np.arange(1, n))), 0]
  return [int(v) for v in rng.permutation(n)]


@pytest.mark.parametrize("has_depot_endpoints", [False, True], ids=["cyclic", "depot_endpoints"])
def test_one_pass_realises_the_brute_force_steepest_move(has_depot_endpoints: bool) -> None:
  """WHAT: one `best` pass on 40 random `n = 9` instances versus the brute-force oracle.

  WHY: a wrong delta formula or a truncated cut range makes the scan miss the true steepest
  move. The oracle recomputes full tour costs, so it shares no formula with the code.

  EXPECTED: the pass cost equals `cost + oracle_best_delta` on every instance.
  """
  n = 9
  for seed in range(40):
    matrix = _symmetric_matrix(n, seed)
    context = ProblemContext(
      _explicit_problem(f"oracle_{seed}", matrix, has_depot_endpoints=has_depot_endpoints), xp=np, seed=seed
    )
    route = _random_route(n, seed, has_depot_endpoints=has_depot_endpoints)
    delta, case = _oracle_best(route, matrix, has_depot_endpoints=has_depot_endpoints)

    improved = LocalSearchCPUTourThreeOpt(max_iterations=1, mode="best").improve(
      np.asarray(route, dtype=np.int32), context
    )

    assert _oracle_cost([int(v) for v in improved], matrix, has_depot_endpoints=has_depot_endpoints) == (
      _oracle_cost(route, matrix, has_depot_endpoints=has_depot_endpoints) + delta
    ), f"seed={seed} oracle case={case}"


@pytest.mark.parametrize("has_depot_endpoints", [False, True], ids=["cyclic", "depot_endpoints"])
@pytest.mark.parametrize("case", sorted(_ARRANGEMENTS))
def test_planted_reconnection_case_is_discovered(case: int, has_depot_endpoints: bool) -> None:
  """WHAT: plant the optimum as exactly one reconnection `case` of the identity route.

  WHY: every edge of the planted tour costs 1 and every other edge 100, so the only
  minimum-cost tour is the one produced by `case` at cuts `(0, 3, 6)`; a scan that lacks
  that reconnection stops on a worse tour. Cases 1-3 are plain segment reversals, which
  cases 4-7 also reach whenever one segment holds a single stop (`S1' == S1`), so the
  exhaustive neighbourhood stays complete without them; their delta formulas are pinned by
  `test_scalar_delta_matches_recomputed_cost_for_every_case`. Cases 4-7 are distinct 3-opt
  moves: each row fails when its own case is removed from the scan.

  EXPECTED: one `best` pass lands on the planted tour, whose cost is the minimum possible.
  """
  n = 9 if not has_depot_endpoints else 8
  route = list(range(n)) if not has_depot_endpoints else [*range(n), 0]
  i, j, k = 0, 3, 6
  rev1, rev2, swap = _ARRANGEMENTS[case]
  s1, s2 = route[i + 1 : j + 1], route[j + 1 : k + 1]
  first, second = (s1[::-1] if rev1 else s1), (s2[::-1] if rev2 else s2)
  planted = route[: i + 1] + (second + first if swap else first + second) + route[k + 1 :]
  matrix = np.full((n, n), 100, dtype=np.int32)
  np.fill_diagonal(matrix, 0)
  last = len(planted) - 1 if has_depot_endpoints else len(planted)
  for pos in range(last):
    u, v = planted[pos], planted[(pos + 1) % len(planted)]
    matrix[u, v] = matrix[v, u] = 1
  context = ProblemContext(
    _explicit_problem(f"planted_{case}", matrix, has_depot_endpoints=has_depot_endpoints), xp=np, seed=1
  )

  improved = LocalSearchCPUTourThreeOpt(max_iterations=1, mode="best").improve(
    np.asarray(route, dtype=np.int32), context
  )

  assert _oracle_cost([int(v) for v in improved], matrix, has_depot_endpoints=has_depot_endpoints) == _oracle_cost(
    planted, matrix, has_depot_endpoints=has_depot_endpoints
  )


def test_scalar_delta_matches_recomputed_cost_for_every_case() -> None:
  """WHAT: `three_opt_delta` for all cases and cut triples of one tour against full recomputation.

  WHY: the CPU scan and the GPU parity checks both price moves with this function.

  EXPECTED: exact integer equality with `cost(rearranged) - cost(tour)`.
  """
  n = 8
  matrix = _symmetric_matrix(n, 7)
  route = list(range(n))
  base = _oracle_cost(route, matrix, has_depot_endpoints=False)
  for i, j, k in itertools.combinations(range(n - 1), 3):
    for case, (rev1, rev2, swap) in _ARRANGEMENTS.items():
      s1, s2 = route[i + 1 : j + 1], route[j + 1 : k + 1]
      first, second = (s1[::-1] if rev1 else s1), (s2[::-1] if rev2 else s2)
      body = second + first if swap else first + second
      expected = _oracle_cost(route[: i + 1] + body + route[k + 1 :], matrix, has_depot_endpoints=False) - base
      assert three_opt_delta(np.asarray(route), matrix, i, j, k, case) == expected, (i, j, k, case)


@pytest.mark.parametrize("fixture", ["burma14_problem", "berlin52_problem"])
@pytest.mark.parametrize("mode", ["best", "multi_move"])
@pytest.mark.parametrize("candidate_k", [None, 5])
def test_fixture_tours_stay_permutations_and_never_get_worse(
  request: pytest.FixtureRequest, fixture: str, mode: ThreeOptCPUMode, candidate_k: int | None
) -> None:
  """WHAT: `burma14` / `berlin52` populations refined for 3 passes, cost recomputed from the matrix.

  WHY: a corrupt reversal or a wrong delta shows up as a lost city or a cost increase.

  EXPECTED: each row is a permutation of `0..n-1` and costs no more than its input.
  """
  problem: Problem = request.getfixturevalue(fixture)
  context = ProblemContext(problem, xp=np, seed=3)
  matrix = context.get_cpu_distances()
  rng = np.random.default_rng(5)
  population = np.stack([rng.permutation(problem.dimension) for _ in range(6)]).astype(np.int32)

  improved = np.asarray(
    LocalSearchCPUTourThreeOpt(max_iterations=3, mode=mode, candidate_k=candidate_k).improve_batch(population, context)
  )

  for before, after in zip(population, improved, strict=True):
    assert sorted(after.tolist()) == list(range(problem.dimension))
    assert _oracle_cost(after.tolist(), matrix, has_depot_endpoints=False) <= _oracle_cost(
      before.tolist(), matrix, has_depot_endpoints=False
    )
  assert tour_cost(improved[0], matrix) < tour_cost(population[0], matrix)


def test_converges_to_a_three_opt_local_optimum_on_burma14(burma14_problem: Problem) -> None:
  """WHAT: iterate `best` to convergence on `burma14`, then ask the brute-force oracle for a move.

  WHY: a missing case or a truncated cut range leaves improving moves that the scan never
  sees, so the fixed point is not a 3-opt local optimum.

  EXPECTED: the oracle finds no improving move (best delta `0`).
  """
  context = ProblemContext(burma14_problem, xp=np, seed=1)
  matrix = context.get_cpu_distances()
  route = np.random.default_rng(9).permutation(burma14_problem.dimension).astype(np.int32)

  final = LocalSearchCPUTourThreeOpt(max_iterations=500, mode="best").improve(route, context)

  assert _oracle_best(final.tolist(), matrix, has_depot_endpoints=False) == (0, 0)


def test_multi_move_pass_is_at_least_as_good_as_one_steepest_move(berlin52_problem: Problem) -> None:
  """WHAT: one `multi_move` pass versus one `best` pass on the same `berlin52` tours.

  WHY: the steepest anchor move is always selected first and never invalidated, so
  the disjoint batch can only add further negative deltas.

  EXPECTED: `multi_move` cost <= `best` cost on every row.
  """
  context = ProblemContext(berlin52_problem, xp=np, seed=1)
  matrix = context.get_cpu_distances()
  rng = np.random.default_rng(2)
  population = np.stack([rng.permutation(berlin52_problem.dimension) for _ in range(4)]).astype(np.int32)

  best = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1, mode="best").improve_batch(population, context))
  multi = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1, mode="multi_move").improve_batch(population, context))

  for row_best, row_multi in zip(best, multi, strict=True):
    assert tour_cost(row_multi, matrix) <= tour_cost(row_best, matrix)


def test_candidate_neighbourhood_is_a_subset_of_the_exhaustive_one(berlin52_problem: Problem) -> None:
  """WHAT: one `best` pass with `candidate_k=5` versus the exhaustive pass.

  WHY: candidate pruning only removes moves, so it can never find a steeper one.

  EXPECTED: exhaustive cost <= candidate cost <= input cost on every row.
  """
  context = ProblemContext(berlin52_problem, xp=np, seed=1)
  matrix = context.get_cpu_distances()
  rng = np.random.default_rng(4)
  population = np.stack([rng.permutation(berlin52_problem.dimension) for _ in range(6)]).astype(np.int32)

  exhaustive = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1).improve_batch(population, context))
  pruned = np.asarray(LocalSearchCPUTourThreeOpt(max_iterations=1, candidate_k=5).improve_batch(population, context))

  for raw, full, cand in zip(population, exhaustive, pruned, strict=True):
    assert tour_cost(full, matrix) <= tour_cost(cand, matrix) <= tour_cost(raw, matrix)


@pytest.mark.parametrize("mode", ["best", "multi_move"])
def test_minimal_closed_route_with_three_stops_is_unchanged(mode: ThreeOptCPUMode) -> None:
  """WHAT: depot-bounded `[0, 1, 0]` (`n == 3`) and a cyclic `n == 3` tour.

  WHY: with fewer than four positions there are no three distinct cuts, and the depot
  endpoints must survive the call (`testing.instructions.md` §7).

  EXPECTED: the output equals the input.
  """
  matrix = _symmetric_matrix(4, 1)
  depot_ctx = ProblemContext(_explicit_problem("depot3", matrix, has_depot_endpoints=True), xp=np, seed=1)
  cyclic_ctx = ProblemContext(_explicit_problem("cyclic3", matrix, has_depot_endpoints=False), xp=np, seed=1)
  strategy = LocalSearchCPUTourThreeOpt(max_iterations=5, mode=mode)

  np.testing.assert_array_equal(strategy.improve(np.array([0, 1, 0], dtype=np.int32), depot_ctx), [0, 1, 0])
  np.testing.assert_array_equal(strategy.improve(np.array([2, 0, 1], dtype=np.int32), cyclic_ctx), [2, 0, 1])


@pytest.mark.parametrize("route", [[0, 5, 18, 0], [0, 5, 12, 19, 8, 0]], ids=["two_stops", "four_stops"])
def test_sparse_cvrp_sub_route_keeps_depots_and_matches_oracle(route: list[int]) -> None:
  """WHAT: sub-routes whose node ids exceed their length (`route.max() >= len(route)`, `BUG-19`).

  WHY: indexing the distance matrix by position instead of node id, or freeing a depot
  endpoint, breaks exactly these routes; `candidate_k` must fall back to the exhaustive scan.

  EXPECTED: both depots stay, the multiset is preserved, and the pass cost equals the
  brute-force optimum, also when `candidate_k` is requested.
  """
  matrix = _symmetric_matrix(20, 11)
  context = ProblemContext(_explicit_problem("sparse", matrix, has_depot_endpoints=True), xp=np, seed=1)
  expected_delta, _ = _oracle_best(route, matrix, has_depot_endpoints=True)

  for candidate_k in (None, 4):
    improved = LocalSearchCPUTourThreeOpt(max_iterations=1, candidate_k=candidate_k).improve(
      np.asarray(route, dtype=np.int32), context
    )
    out = [int(v) for v in improved]
    assert out[0] == 0 and out[-1] == 0
    assert sorted(out) == sorted(route)
    assert (
      _oracle_cost(out, matrix, has_depot_endpoints=True)
      == _oracle_cost(route, matrix, has_depot_endpoints=True) + expected_delta
    )


def test_constructor_validation_and_open_path_acceptance(burma14_problem: Problem) -> None:
  """WHAT: invalid mode and negative parameters; an open path on burma14 (`DP18-8`).

  WHY: invalid arguments must fail loudly; an open path is a supported topology since Task 18.12
  and must be improved under the open-path cost (oracle tests: `test_unit_three_opt_open_path.py`).

  EXPECTED: `ValueError` naming the offending argument; the open path stays a permutation and its
  open cost does not grow.
  """
  with pytest.raises(ValueError, match="Invalid 3-opt CPU mode"):
    LocalSearchCPUTourThreeOpt(mode="first")  # type: ignore[arg-type]  # deliberately outside the Literal
  with pytest.raises(ValueError, match="max_iterations"):
    LocalSearchCPUTourThreeOpt(max_iterations=-1)
  with pytest.raises(ValueError, match="inner_candidate_k"):
    LocalSearchCPUTourThreeOpt(inner_candidate_k=-1)

  open_ctx = ProblemContext(burma14_problem.with_constraints(return_to_depot=False), xp=np, seed=1)
  start = np.arange(burma14_problem.dimension, dtype=np.int32)
  final = LocalSearchCPUTourThreeOpt().improve(start, open_ctx)
  matrix = open_ctx.get_cpu_distances().astype(np.int64)
  assert sorted(final.tolist()) == start.tolist()
  assert tour_cost(final, matrix, has_depot_endpoints=True) <= tour_cost(start, matrix, has_depot_endpoints=True)
