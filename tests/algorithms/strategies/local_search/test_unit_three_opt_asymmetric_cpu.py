"""CPU directed 3-opt on `ATSP` and the `ValueError` guard of the symmetric 3-opt (`DP18-9`, `BUG-140`).

The symmetric 3-opt deltas ignore that a reversed segment flips its arcs and that cases 5, 6 and 7 read
`e->b`, `e->c` and `d->b`. The oracle is the full tour cost recomputed from the matrix
(`tests/conftest.py::directed_tour_cost`), which shares no code with the prefix vector `G`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import (
  LocalSearchCPUTourThreeOpt,
  LocalSearchCPUTourThreeOptAsymmetric,
)
from algorithms.strategies.local_search.directed_helpers import directed_flip_prefix
from algorithms.strategies.local_search.three_opt import apply_three_opt_case, three_opt_delta
from data_models.problem import Problem
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Callable, Iterator

  from algorithms.strategies.local_search import ThreeOptCPUMode

CPU_MODES: list[ThreeOptCPUMode] = ["best", "multi_move"]
SIZES_AND_SEEDS: list[tuple[int, int]] = [(n, seed) for n in (6, 9, 13) for seed in range(4)]


def _all_moves(n: int) -> Iterator[tuple[int, int, int, int]]:
  """Every `(i, j, k, case)` of a cyclic tour, including case 3 at `(0, n - 1)`."""
  for i in range(n - 2):
    for j in range(i + 1, n - 1):
      if j > i + 1:
        yield i, j, j, 1
      for k in range(j + 1, n):
        for case_id in range(2, 8):
          if case_id == 2 and k == j + 1:
            continue
          yield i, j, k, case_id


def _best_oracle_move(
  tour: np.ndarray, matrix: np.ndarray, oracle: Callable[[np.ndarray, np.ndarray], int]
) -> tuple[int, int]:
  """Return `(smallest recomputed cost change, case that attains it)` over every directed move."""
  base = oracle(tour, matrix)
  best, best_case = 0, 0
  for i, j, k, case_id in _all_moves(len(tour)):
    delta = oracle(apply_three_opt_case(tour, i, j, k, case_id), matrix) - base
    if delta < best:
      best, best_case = delta, case_id
  return best, best_case


@pytest.mark.parametrize(("n", "seed"), SIZES_AND_SEEDS)
def test_every_case_delta_equals_the_recomputed_directed_cost(
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: For all 7 cases at every cut triple, `three_opt_delta(..., prefix=G)` is the recomputed cost change.

  WHY: Each case flips a different segment set (S1 for 1, 4, 6; S2 for 2, 4, 7; the block for 3; none
  for 5) and reads different arcs; one wrong term mis-prices exactly one case (`BUG-140`).
  EXPECTED: equality for every `(i, j, k, case)`, case 3 at `(0, n - 1)` included.
  """
  matrix = make_asymmetric_matrix(n, seed)
  tour = np.random.default_rng(seed + 100).permutation(n).astype(np.int32)
  prefix = directed_flip_prefix(tour, matrix)
  base = directed_tour_cost(tour, matrix)

  seen_cases: set[int] = set()
  for i, j, k, case_id in _all_moves(n):
    real = directed_tour_cost(apply_three_opt_case(tour, i, j, k, case_id), matrix) - base
    assert three_opt_delta(tour, matrix, i, j, k, case_id, prefix) == real, (i, j, k, case_id)
    seen_cases.add(case_id)
  assert seen_cases == set(range(1, 8))


def test_bug_124_case_4_example_is_fixed(
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: The 12-city case-4 instance of `analysis-3opt.md` section 7: formula -49, real change -31.

  WHY: This is the recorded `BUG-140` reproduction; the directed delta must be the real -31.
  EXPECTED: symmetric formula -49, directed delta -31, recomputed -31.
  """
  n = 12
  rng = np.random.default_rng(0)
  matrix = rng.integers(1, 100, (n, n)).astype(np.int32)
  np.fill_diagonal(matrix, 0)
  tour = rng.permutation(n).astype(np.int32)
  moved = apply_three_opt_case(tour, 1, 4, 8, 4)
  real = directed_tour_cost(moved, matrix) - directed_tour_cost(tour, matrix)

  assert three_opt_delta(tour, matrix, 1, 4, 8, 4) == -49
  assert three_opt_delta(tour, matrix, 1, 4, 8, 4, directed_flip_prefix(tour, matrix)) == real == -31
  assert make_explicit_context(matrix, "ATSP").problem.problem_type == "ATSP"


@pytest.mark.parametrize(("n", "seed"), [(n, seed) for n in (6, 9, 13) for seed in range(8)])
def test_best_mode_applies_the_true_steepest_directed_move(
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: One `best` pass changes the recomputed cost by exactly the minimum over every move.

  WHY: The vectorised scan prices all 7 cases at once; a mispriced case either hides the true
  minimum or applies a move whose real change differs from its delta.
  EXPECTED: new cost = old cost + min recomputed change when negative, else the tour is untouched.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  tour = np.random.default_rng(seed + 7).permutation(n).astype(np.int32)

  improved = LocalSearchCPUTourThreeOptAsymmetric(max_iterations=1, mode="best").improve(tour, context)

  expected, _ = _best_oracle_move(tour, matrix, directed_tour_cost)
  assert sorted(improved.tolist()) == list(range(n))
  if expected < 0:
    assert directed_tour_cost(improved, matrix) == directed_tour_cost(tour, matrix) + expected
  else:
    assert np.array_equal(improved, tour)


def test_oracle_steepest_moves_cover_all_seven_cases(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Across the instances of the steepest-move test, cases 2..7 each win somewhere.

  WHY: The steepest-move test only exercises the cases that win; without this coverage a case could be
  mispriced upwards and never noticed. Case 1 is a strict sub-move of the pure 3-opt neighbourhood and
  never wins here; the exhaustive per-case test and the local-optimum test price it.
  EXPECTED: the winning-case set contains 2, 3, 4, 5, 6 and 7.
  """
  winners: set[int] = set()
  for n in (6, 9, 13):
    for seed in range(8):
      matrix = make_asymmetric_matrix(n, seed)
      tour = np.random.default_rng(seed + 7).permutation(n).astype(np.int32)
      winners.add(_best_oracle_move(tour, matrix, directed_tour_cost)[1])
  assert {2, 3, 4, 5, 6, 7} <= winners, sorted(winners)


@pytest.mark.parametrize("mode", CPU_MODES)
@pytest.mark.parametrize(("n", "seed"), SIZES_AND_SEEDS)
def test_every_mode_descends_to_a_directed_local_optimum(
  mode: ThreeOptCPUMode,
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Repeated passes strictly lower the recomputed directed cost and stop at a local optimum.

  WHY: A mispriced move worsens the real cost or hides an improving one; `multi_move` also relies on
  the deltas of disjoint spans being additive.
  EXPECTED: cost strictly decreases at every changing pass; the final tour has no improving move.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  tour = np.random.default_rng(seed + 11).permutation(n).astype(np.int32)
  strategy = LocalSearchCPUTourThreeOptAsymmetric(max_iterations=1, mode=mode)

  for _ in range(10 * n * n):
    cost_before = directed_tour_cost(tour, matrix)
    stepped = strategy.improve(tour, context)
    if np.array_equal(stepped, tour):
      break
    assert sorted(stepped.tolist()) == list(range(n))
    assert directed_tour_cost(stepped, matrix) < cost_before
    tour = stepped
  else:
    pytest.fail("directed 3-opt did not converge")

  assert _best_oracle_move(tour, matrix, directed_tour_cost)[0] == 0


@pytest.mark.parametrize("mode", CPU_MODES)
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize(("n", "seed"), [(9, 0), (16, 1), (30, 2)])
def test_symmetric_matrix_gives_the_same_tours_as_the_symmetric_class(
  mode: ThreeOptCPUMode,
  skip: bool,
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: On a symmetric matrix the Asymmetric class and the symmetric class return equal arrays.

  WHY: `G` is the zero vector there, and the extra move (case 3 at `(0, n - 1)`) has delta 0, which no
  strict-improvement rule accepts, so the anchor order and every decision coincide.
  EXPECTED: bit-identical routes for a 4-tour batch, with and without `skip_redundant_two_opt_cases`.
  """
  raw = make_asymmetric_matrix(n, seed)
  matrix = np.minimum(raw, raw.T).astype(np.int32)
  context = make_explicit_context(matrix, "TSP", seed)
  batch = np.stack([np.random.default_rng(seed * 10 + r).permutation(n) for r in range(4)]).astype(np.int32)

  directed = LocalSearchCPUTourThreeOptAsymmetric(
    max_iterations=50, mode=mode, skip_redundant_two_opt_cases=skip
  ).improve_batch(batch, context)
  symmetric = LocalSearchCPUTourThreeOpt(max_iterations=50, mode=mode, skip_redundant_two_opt_cases=skip).improve_batch(
    batch, context
  )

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

  plain = LocalSearchCPUTourThreeOptAsymmetric(max_iterations=30, mode="best").improve(tour, context)
  pruned = LocalSearchCPUTourThreeOptAsymmetric(max_iterations=30, mode="best", candidate_k=3).improve(tour, context)

  assert np.array_equal(plain, pruned)


@pytest.mark.parametrize("n", range(10, 17))
def test_skip_flag_keeps_reachable_arrays_and_best_directed_delta_on_atsp(
  n: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
) -> None:
  """WHAT: Dropping cases 2 and 3 changes neither the reachable arrays nor the best directed delta.

  WHY: `skip_redundant_two_opt_cases` is valid on a symmetric matrix because cases 2 and 3 are 2-opt moves
  that case 1 and pure 3-opt cases reach at other triples. On a directed matrix mirrored arrays no longer
  cost the same, so the argument must hold combinatorially (same arrays) and numerically (same best delta).
  EXPECTED: equal array sets and equal minimum delta, `n` from 10 to 16, three seeds each.
  """
  for seed in range(3):
    matrix = make_asymmetric_matrix(n, 100 * n + seed).astype(np.int64)
    tour = np.random.default_rng(100 * n + seed).permutation(n).astype(np.int32)
    prefix = directed_flip_prefix(tour, matrix)
    reachable: dict[bool, set[bytes]] = {False: set(), True: set()}
    best: dict[bool, int] = {False: 0, True: 0}
    for i, j, k, case_id in _all_moves(n):
      array = apply_three_opt_case(tour, i, j, k, case_id).tobytes()
      delta = three_opt_delta(tour, matrix, i, j, k, case_id, prefix)
      reachable[False].add(array)
      best[False] = min(best[False], delta)
      if case_id not in (2, 3):
        reachable[True].add(array)
        best[True] = min(best[True], delta)
    assert reachable[False] == reachable[True], (n, seed)
    assert best[False] == best[True], (n, seed)


@pytest.mark.parametrize("method", ["improve", "improve_batch"])
def test_symmetric_three_opt_rejects_atsp(
  method: str,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `LocalSearchCPUTourThreeOpt` raises `ValueError` when the context declares `ATSP`.

  WHY: Today it accepts ATSP silently and misprices the moves (`BUG-140`); this test fails on that code.
  EXPECTED: `ValueError` naming the Asymmetric twin, whatever the matrix values.
  """
  context = make_explicit_context(make_asymmetric_matrix(8, 0), "ATSP")

  with pytest.raises(ValueError, match="LocalSearchCPUTourThreeOptAsymmetric"):
    getattr(LocalSearchCPUTourThreeOpt(), method)(np.arange(8, dtype=np.int32), context)


def test_symmetric_three_opt_still_accepts_tsp(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: The guard keys on `ATSP` only. WHY: `TSP` is the class's own domain. EXPECTED: a valid permutation."""
  matrix = np.minimum(make_asymmetric_matrix(8, 0), make_asymmetric_matrix(8, 0).T).astype(np.int32)
  improved = LocalSearchCPUTourThreeOpt().improve(np.arange(8, dtype=np.int32), make_explicit_context(matrix, "TSP"))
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
  strategy = LocalSearchCPUTourThreeOptAsymmetric()

  for context in (open_context, _cvrp_context(matrix)):
    with pytest.raises(ValueError, match="full cyclic tours"):
      strategy.improve_batch(np.arange(8, dtype=np.int32), context)
    with pytest.raises(ValueError, match="full cyclic tours"):
      strategy.improve(np.arange(8, dtype=np.int32), context)
