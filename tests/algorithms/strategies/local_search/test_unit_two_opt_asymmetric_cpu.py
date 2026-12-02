"""CPU directed 2-opt on `ATSP` and the `ValueError` guard of the symmetric classes (`DP18-9`, `BUG-140`).

The symmetric 2-opt gain ignores that reversing a segment flips its arcs, which only costs
nothing when `d(u, v) == d(v, u)`. The oracle is the full tour cost recomputed from the matrix
(`tests/conftest.py::directed_tour_cost`), which shares no code with the prefix vector `G`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPUTourTwoOpt, LocalSearchCPUTourTwoOptAsymmetric
from algorithms.strategies.local_search.directed_helpers import directed_flip_prefix
from algorithms.strategies.local_search.directed_helpers import directed_tour_cost as production_directed_cost
from data_models.problem import Problem
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Callable

  from algorithms.strategies.local_search import TwoOptCPUMode

CPU_MODES: list[TwoOptCPUMode] = ["best", "first", "multi_move"]
SIZES_AND_SEEDS: list[tuple[int, int]] = [(n, seed) for n in (5, 8, 13, 24) for seed in range(4)]


def _reverse(tour: np.ndarray, i: int, j: int) -> np.ndarray:
  """Return `tour` with `tour[i + 1 : j + 1]` reversed."""
  moved = tour.copy()
  moved[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
  return moved


def _best_oracle_delta(tour: np.ndarray, matrix: np.ndarray, oracle: Callable[[np.ndarray, np.ndarray], int]) -> int:
  """Smallest recomputed cost change over every directed 2-opt pair, `(0, n - 1)` included."""
  n = len(tour)
  base = oracle(tour, matrix)
  return min(oracle(_reverse(tour, i, j), matrix) - base for i in range(n - 2) for j in range(i + 2, n))


@pytest.mark.parametrize(("n", "seed"), SIZES_AND_SEEDS)
def test_prefix_vector_prices_every_segment_flip_exactly(
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: `G_y - G_x` equals the recomputed cost of flipping the arcs inside `tour[x..y]`.

  WHY: It is the term the symmetric delta omits (`BUG-140`); every directed delta relies on it.
  EXPECTED: for all `0 <= x < y < n`, reversing `tour[x..y]` in place changes the cost by
  `(boundary arcs change) + G_y - G_x`, so the in-segment part alone is `G_y - G_x`.
  """
  matrix = make_asymmetric_matrix(n, seed)
  tour = np.random.default_rng(seed + 100).permutation(n).astype(np.int32)
  prefix = directed_flip_prefix(tour, matrix)

  assert prefix[0] == 0
  for x in range(n):
    for y in range(x + 1, n):
      inside_before = sum(int(matrix[tour[k], tour[k + 1]]) for k in range(x, y))
      reversed_segment = tour[x : y + 1][::-1]
      inside_after = sum(int(matrix[reversed_segment[k], reversed_segment[k + 1]]) for k in range(y - x))
      assert int(prefix[y] - prefix[x]) == inside_after - inside_before
  assert production_directed_cost(tour, matrix) == directed_tour_cost(tour, matrix)
  assert production_directed_cost(tour, matrix, closed=False) == directed_tour_cost(tour, matrix) - int(
    matrix[tour[-1], tour[0]]
  )


@pytest.mark.parametrize(("n", "seed"), SIZES_AND_SEEDS)
def test_best_mode_move_delta_equals_recomputed_directed_cost(
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: One `best` pass applies the steepest move, priced exactly as the recomputed cost change.

  WHY: Steepest descent picks the minimum delta; if any pair were mispriced, the chosen move would
  differ from the true minimum or the cost change would not match it (`BUG-140`).
  EXPECTED: new cost = old cost + min over all pairs of the recomputed change (when negative),
  otherwise the tour is untouched.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  tour = np.random.default_rng(seed + 7).permutation(n).astype(np.int32)

  improved = LocalSearchCPUTourTwoOptAsymmetric(max_iterations=1, mode="best").improve(tour, context)

  expected_delta = _best_oracle_delta(tour, matrix, directed_tour_cost)
  assert sorted(improved.tolist()) == list(range(n))
  if expected_delta < 0:
    assert directed_tour_cost(improved, matrix) == directed_tour_cost(tour, matrix) + expected_delta
  else:
    assert np.array_equal(improved, tour)


@pytest.mark.parametrize("mode", CPU_MODES)
@pytest.mark.parametrize(("n", "seed"), SIZES_AND_SEEDS)
def test_every_mode_descends_to_a_directed_local_optimum(
  mode: TwoOptCPUMode,
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Repeated passes strictly lower the recomputed directed cost and stop at a local optimum.

  WHY: A mispriced move either worsens the real cost (cost rises) or hides an improving move
  (the optimum is not one). `multi_move` additionally relies on the deltas of disjoint windows
  being additive.
  EXPECTED: cost strictly decreases at every changing pass; the final tour has no improving pair.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  tour = np.random.default_rng(seed + 11).permutation(n).astype(np.int32)
  strategy = LocalSearchCPUTourTwoOptAsymmetric(max_iterations=1, mode=mode)

  for _ in range(10 * n * n):
    cost_before = directed_tour_cost(tour, matrix)
    stepped = strategy.improve(tour, context)
    if np.array_equal(stepped, tour):
      break
    assert sorted(stepped.tolist()) == list(range(n))
    assert directed_tour_cost(stepped, matrix) < cost_before
    tour = stepped
  else:
    pytest.fail("directed 2-opt did not converge")

  assert _best_oracle_delta(tour, matrix, directed_tour_cost) >= 0


def test_bug_124_flip_cost_is_the_missing_term(
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Six cities with two one-way arcs (+10): the symmetric formula says -20, the real change is 0.

  WHY: `BUG-140` — the move reverses `tour[1:4]`, flipping arcs `1->2` and `2->3`, whose reverse
  arcs cost 10 more each, which cancels the -20 the four boundary arcs promise.
  EXPECTED: the formula `d(a,c) + d(b,d) - d(a,b) - d(c,d)` is -20, the recomputed change is 0, and
  the Asymmetric class does not take that move.
  """
  matrix = np.full((6, 6), 50, dtype=np.int32)
  np.fill_diagonal(matrix, 0)
  matrix[0, 1] = matrix[1, 0] = 30
  matrix[3, 4] = matrix[4, 3] = 30
  matrix[0, 3] = matrix[3, 0] = 20
  matrix[1, 4] = matrix[4, 1] = 20
  matrix[2, 1] = matrix[3, 2] = 60  # the two one-way arcs: reversed direction costs +10
  tour = np.arange(6, dtype=np.int32)
  a, b, c, d = 0, 1, 3, 4

  formula = int(matrix[a, c] + matrix[b, d] - matrix[a, b] - matrix[c, d])
  real = directed_tour_cost(_reverse(tour, 0, 3), matrix) - directed_tour_cost(tour, matrix)

  assert formula == -20
  assert real == 0
  assert int(directed_flip_prefix(tour, matrix)[3] - directed_flip_prefix(tour, matrix)[1]) == 20

  context = make_explicit_context(matrix, "ATSP")
  improved = LocalSearchCPUTourTwoOptAsymmetric(max_iterations=1, mode="best").improve(tour, context)
  best = _best_oracle_delta(tour, matrix, directed_tour_cost)
  assert directed_tour_cost(improved, matrix) - directed_tour_cost(tour, matrix) == min(best, 0)
  assert not np.array_equal(improved, _reverse(tour, 0, 3))


@pytest.mark.parametrize("mode", CPU_MODES)
@pytest.mark.parametrize(("n", "seed"), [(9, 0), (16, 1), (30, 2)])
def test_symmetric_matrix_gives_the_same_tours_as_the_symmetric_class(
  mode: TwoOptCPUMode,
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: On a symmetric matrix the Asymmetric class and the symmetric class return equal arrays.

  WHY: `G` is the zero vector there, and the extra pair `(0, n - 1)` has delta 0, which no
  strict-improvement rule accepts, so the scan order and every decision coincide.
  EXPECTED: bit-identical routes for a 4-tour batch.
  """
  raw = make_asymmetric_matrix(n, seed)
  matrix = np.minimum(raw, raw.T).astype(np.int32)
  context = make_explicit_context(matrix, "TSP", seed)
  batch = np.stack([np.random.default_rng(seed * 10 + r).permutation(n) for r in range(4)]).astype(np.int32)

  directed = LocalSearchCPUTourTwoOptAsymmetric(max_iterations=50, mode=mode).improve_batch(batch, context)
  symmetric = LocalSearchCPUTourTwoOpt(max_iterations=50, mode=mode).improve_batch(batch, context)

  assert np.array_equal(directed, symmetric)


def test_candidate_k_falls_back_to_the_exhaustive_scan(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `candidate_k` is accepted and ignored (decision (b) of `DP18-9`).

  WHY: Directed pruning needs outgoing and incoming candidate lists; until then the scan is exhaustive.
  EXPECTED: the same routes with and without `candidate_k`.
  """
  matrix = make_asymmetric_matrix(12, 3)
  context = make_explicit_context(matrix, "ATSP")
  tour = np.random.default_rng(5).permutation(12).astype(np.int32)

  plain = LocalSearchCPUTourTwoOptAsymmetric(max_iterations=30, mode="best").improve(tour, context)
  pruned = LocalSearchCPUTourTwoOptAsymmetric(max_iterations=30, mode="best", candidate_k=3).improve(tour, context)

  assert np.array_equal(plain, pruned)


@pytest.mark.parametrize("symmetric_values", [False, True])
@pytest.mark.parametrize("method", ["improve", "improve_batch"])
def test_symmetric_cpu_class_rejects_atsp(
  method: str,
  symmetric_values: bool,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `LocalSearchCPUTourTwoOpt` raises `ValueError` when the context declares `ATSP`.

  WHY: Today it accepts ATSP silently and misprices the moves (`BUG-140`); this test fails on that code.
  EXPECTED: `ValueError` naming the Asymmetric variant, even for a matrix that happens to be symmetric
  (the declared problem type decides, never the matrix values).
  """
  matrix = make_asymmetric_matrix(8, 0)
  if symmetric_values:
    matrix = np.minimum(matrix, matrix.T).astype(np.int32)
  context = make_explicit_context(matrix, "ATSP")
  strategy = LocalSearchCPUTourTwoOpt()

  with pytest.raises(ValueError, match="Asymmetric"):
    getattr(strategy, method)(np.arange(8, dtype=np.int32), context)


def test_symmetric_cpu_class_still_accepts_tsp(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: The guard keys on `ATSP` only. WHY: `TSP` is the class's own domain. EXPECTED: a valid permutation."""
  matrix = make_asymmetric_matrix(8, 0)
  matrix = np.minimum(matrix, matrix.T).astype(np.int32)
  improved = LocalSearchCPUTourTwoOpt().improve(np.arange(8, dtype=np.int32), make_explicit_context(matrix, "TSP"))
  assert sorted(improved.tolist()) == list(range(8))


def _cvrp_context(matrix: np.ndarray) -> ProblemContext:
  """Depot-bounded `CVRP` context over an explicit matrix."""
  demands = np.ones(matrix.shape[0], dtype=np.int64)
  demands[0] = 0
  problem = Problem(
    name="cvrp_explicit",
    dimension=int(matrix.shape[0]),
    problem_type="CVRP",
    edge_type="EXPLICIT",
    coordinates=None,
    distances=matrix,
    capacity=100,
    demands=demands,
  )
  return ProblemContext(problem, xp=np, seed=0)


def test_asymmetric_cpu_class_rejects_open_and_depot_bounded_topologies(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: The Asymmetric class accepts only full cyclic tours.

  WHY: The wrap-around arc and `G` are priced for a Hamiltonian cycle only (scope of `DP18-9`).
  EXPECTED: `ValueError` for an open path and for a depot-bounded `CVRP` route.
  """
  matrix = make_asymmetric_matrix(8, 1)
  closed = make_explicit_context(matrix, "ATSP")
  open_context = ProblemContext(closed.problem.with_constraints(return_to_depot=False), xp=np, seed=0)
  strategy = LocalSearchCPUTourTwoOptAsymmetric()

  for context in (open_context, _cvrp_context(matrix)):
    with pytest.raises(ValueError, match="full cyclic tours"):
      strategy.improve_batch(np.arange(8, dtype=np.int32), context)
