"""GPU directed 3-opt on `ATSP` and the `ValueError` guard of the symmetric GPU class (`DP18-9`, `BUG-140`).

The three kernels (`batch`, `multi_move`, `naive`) are the symmetric sources compiled with
`-DTHREE_OPT_DIRECTED=1`. The oracle is the full tour cost recomputed from the matrix
(`tests/conftest.py::directed_tour_cost`); for `n` too large to enumerate every move in Python the CPU
class, itself checked against that enumeration in `test_unit_three_opt_asymmetric_cpu.py`, stands in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import (
  LocalSearchCPUTourThreeOptAsymmetric,
  LocalSearchGPUTourThreeOpt,
  LocalSearchGPUTourThreeOptAsymmetric,
)
from algorithms.strategies.local_search.three_opt import apply_three_opt_case
from data_models.problem import Problem
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Callable

  from algorithms.strategies.local_search import ThreeOptGPUMode

GPU_MODES: list[ThreeOptGPUMode] = ["batch", "multi_move", "naive"]
#: `70` spans two scan chunks of the 64-thread block; `40` with a tiny budget reads the global tour.
CASES: list[tuple[int, int, int]] = [
  (5, 0, 4_096),
  (8, 1, 4_096),
  (13, 2, 4_096),
  (24, 3, 4_096),
  (70, 4, 4_096),
  (40, 5, 16),
]
#: Largest `n` whose every move is recomputed in Python.
BRUTE_FORCE_MAX_N = 13


def _best_change(tour: np.ndarray, matrix: np.ndarray, oracle: Callable[[np.ndarray, np.ndarray], int]) -> int:
  """Smallest recomputed cost change over every directed 3-opt move (cases 1..7, `(0, n - 1)` included)."""
  n = len(tour)
  base = oracle(tour, matrix)
  best = 0
  for i in range(n - 2):
    for j in range(i + 1, n - 1):
      for k in range(j, n):
        cases = [1] if k == j else range(2, 8)
        if k == j and j == i + 1:
          continue
        for case_id in cases:
          if case_id == 2 and k == j + 1:
            continue
          best = min(best, oracle(apply_three_opt_case(tour, i, j, k, case_id), matrix) - base)
  return best


def _expected_change(
  tour: np.ndarray,
  matrix: np.ndarray,
  context: ProblemContext,
  oracle: Callable[[np.ndarray, np.ndarray], int],
) -> int:
  """Steepest cost change of one pass: brute force when small, else the verified CPU class."""
  if len(tour) <= BRUTE_FORCE_MAX_N:
    return _best_change(tour, matrix, oracle)
  after = LocalSearchCPUTourThreeOptAsymmetric(max_iterations=1, mode="best").improve(tour, context)
  return oracle(after, matrix) - oracle(tour, matrix)


def _batch(n: int, seed: int, rows: int = 4) -> np.ndarray:
  """`rows` random permutations of `n` cities."""
  return np.stack([np.random.default_rng(seed * 100 + r).permutation(n) for r in range(rows)]).astype(np.int32)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["batch", "naive"])
@pytest.mark.parametrize(("n", "seed", "shared"), CASES)
def test_steepest_move_delta_equals_recomputed_directed_cost(
  mode: ThreeOptGPUMode,
  n: int,
  seed: int,
  shared: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: One `batch`/`naive` pass applies the steepest move, priced as the recomputed cost change.

  WHY: The kernel adds flips `G_y - G_x` built by a block scan and reads `e->b`, `e->c`, `d->b`; a wrong
  scan, index or arc would pick another move or change the real cost differently.
  EXPECTED: per route, new cost = old cost + steepest recomputed change (when negative).
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  routes = _batch(n, seed)
  strategy = LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1, mode=mode, max_shared_tour_cities=shared)

  improved = np.asarray(strategy.improve_batch(routes, context))

  for before, after in zip(routes, improved, strict=True):
    assert sorted(after.tolist()) == list(range(n))
    expected = _expected_change(before, matrix, context, directed_tour_cost)
    assert directed_tour_cost(after, matrix) - directed_tour_cost(before, matrix) == min(expected, 0)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize(("n", "seed", "shared"), CASES[:5])
def test_every_mode_descends_to_a_directed_local_optimum(
  mode: ThreeOptGPUMode,
  n: int,
  seed: int,
  shared: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Repeated one-pass launches strictly lower the recomputed directed cost and stop at an optimum.

  WHY: Covers `multi_move`, whose accepted moves must stay additive, and any mispriced case, case 1 included.
  EXPECTED: no route gets worse; the final tours have no improving move.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  routes = _batch(n, seed, rows=3)
  strategy = LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1, mode=mode, max_shared_tour_cities=shared)

  for _ in range(10 * n * n):
    stepped = np.asarray(strategy.improve_batch(routes, context))
    if np.array_equal(stepped, routes):
      break
    for before, after in zip(routes, stepped, strict=True):
      assert sorted(after.tolist()) == list(range(n))
      assert directed_tour_cost(after, matrix) <= directed_tour_cost(before, matrix)
    assert any(
      directed_tour_cost(after, matrix) < directed_tour_cost(before, matrix)
      for before, after in zip(routes, stepped, strict=True)
    )
    routes = stepped
  else:
    pytest.fail("directed GPU 3-opt did not converge")

  for tour in routes:
    assert _expected_change(tour, matrix, context, directed_tour_cost) == 0


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
def test_bug_124_case_4_instance_is_priced_by_the_real_cost(
  mode: ThreeOptGPUMode,
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: The 12-city instance of `analysis-3opt.md` section 7, where case 4 is priced -49 but costs -31.

  WHY: `BUG-140`; the symmetric formula omits the flips of S1 and S2 and reads the matrix the wrong way.
  EXPECTED: the pass changes the recomputed cost by the true steepest change, never by a formula value.
  """
  rng = np.random.default_rng(0)
  matrix = rng.integers(1, 100, (12, 12)).astype(np.int32)
  np.fill_diagonal(matrix, 0)
  tour = rng.permutation(12).astype(np.int32)
  context = make_explicit_context(matrix, "ATSP")

  improved = np.asarray(
    LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1, mode=mode).improve_batch(tour[np.newaxis, :], context)
  )[0]

  true_best = _best_change(tour, matrix, directed_tour_cost)
  assert directed_tour_cost(improved, matrix) - directed_tour_cost(tour, matrix) == min(true_best, 0)


@pytest.mark.gpu
@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize(("n", "seed", "shared"), [(9, 0, 4_096), (30, 1, 4_096), (50, 2, 16)])
def test_symmetric_matrix_gives_the_same_arrays_as_the_symmetric_class(
  mode: ThreeOptGPUMode,
  skip: bool,
  n: int,
  seed: int,
  shared: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: On a symmetric matrix the Asymmetric and symmetric GPU classes return equal arrays.

  WHY: `G` is zero there and the extra case 3 at `(0, n - 1)` has delta 0, which `delta < best` never takes,
  so the anchor order and every selection coincide.
  EXPECTED: bit-identical routes after up to 20 passes, with and without `skip_redundant_two_opt_cases`.
  """
  raw = make_asymmetric_matrix(n, seed)
  matrix = np.minimum(raw, raw.T).astype(np.int32)
  context = make_explicit_context(matrix, "TSP", seed)
  routes = _batch(n, seed)

  directed = LocalSearchGPUTourThreeOptAsymmetric(
    max_iterations=20, mode=mode, max_shared_tour_cities=shared, skip_redundant_two_opt_cases=skip
  )
  symmetric = LocalSearchGPUTourThreeOpt(
    max_iterations=20, mode=mode, max_shared_tour_cities=shared, skip_redundant_two_opt_cases=skip
  )

  assert np.array_equal(
    np.asarray(directed.improve_batch(routes, context)), np.asarray(symmetric.improve_batch(routes, context))
  )


@pytest.mark.gpu
@pytest.mark.parametrize(("n", "seed"), [(8, 0), (24, 1), (70, 2)])
def test_gpu_batch_and_multi_move_match_cpu_best_cost_after_one_pass(
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: CPU `best` and GPU `batch` apply a steepest move of the same recomputed gain.

  WHY: CPU/GPU parity on the directed neighbourhood; `multi_move` applies the steepest first, so it is no worse.
  EXPECTED: equal costs per route for `batch` (tours may differ on ties); `multi_move` cost <= `batch` cost.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  routes = _batch(n, seed)

  gpu = np.asarray(LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1, mode="batch").improve_batch(routes, context))
  multi = np.asarray(
    LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1, mode="multi_move").improve_batch(routes, context)
  )
  cpu = np.asarray(LocalSearchCPUTourThreeOptAsymmetric(max_iterations=1, mode="best").improve_batch(routes, context))

  assert [directed_tour_cost(t, matrix) for t in gpu] == [directed_tour_cost(t, matrix) for t in cpu]
  assert all(directed_tour_cost(m, matrix) <= directed_tour_cost(g, matrix) for m, g in zip(multi, gpu, strict=True))


@pytest.mark.gpu
@pytest.mark.parametrize("n", [10, 14, 16])
def test_skip_flag_keeps_the_best_directed_delta_on_atsp(
  n: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: With and without `skip_redundant_two_opt_cases` one `batch` pass reaches the same cost on `ATSP`.

  WHY: The CPU enumeration shows equal reachable arrays and best delta; the compiled flag must agree.
  EXPECTED: equal recomputed cost after the pass, per route.
  """
  matrix = make_asymmetric_matrix(n, n)
  context = make_explicit_context(matrix, "ATSP", n)
  routes = _batch(n, n)

  full = np.asarray(LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1).improve_batch(routes, context))
  skipped = np.asarray(
    LocalSearchGPUTourThreeOptAsymmetric(max_iterations=1, skip_redundant_two_opt_cases=True).improve_batch(
      routes, context
    )
  )

  assert [directed_tour_cost(t, matrix) for t in full] == [directed_tour_cost(t, matrix) for t in skipped]


@pytest.mark.gpu
def test_candidate_k_falls_back_to_the_exhaustive_scan(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `candidate_k` is accepted and ignored (decision (b) of `DP18-9`). EXPECTED: same routes."""
  matrix = make_asymmetric_matrix(16, 3)
  context = make_explicit_context(matrix, "ATSP")
  routes = _batch(16, 3)

  plain = LocalSearchGPUTourThreeOptAsymmetric(max_iterations=20).improve_batch(routes, context)
  pruned = LocalSearchGPUTourThreeOptAsymmetric(max_iterations=20, candidate_k=4).improve_batch(routes, context)

  assert np.array_equal(np.asarray(plain), np.asarray(pruned))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
def test_symmetric_gpu_class_rejects_atsp(
  mode: ThreeOptGPUMode,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `LocalSearchGPUTourThreeOpt` raises `ValueError` when the context declares `ATSP`.

  WHY: Today it accepts ATSP silently and misprices the moves (`BUG-140`); this test fails on that code.
  EXPECTED: `ValueError` naming the Asymmetric twin, whatever the matrix values.
  """
  matrix = make_asymmetric_matrix(8, 0)
  context = make_explicit_context(np.minimum(matrix, matrix.T).astype(np.int32), "ATSP")

  with pytest.raises(ValueError, match="LocalSearchGPUTourThreeOptAsymmetric"):
    LocalSearchGPUTourThreeOpt(mode=mode).improve_batch(np.arange(8, dtype=np.int32), context)


@pytest.mark.gpu
def test_asymmetric_gpu_class_rejects_open_and_depot_bounded_topologies(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: The Asymmetric GPU class accepts only full cyclic tours. EXPECTED: `ValueError` otherwise."""
  matrix = make_asymmetric_matrix(8, 1)
  closed = make_explicit_context(matrix, "ATSP")
  open_context = ProblemContext(closed.problem.with_constraints(return_to_depot=False), xp=np, seed=0)
  demands = np.ones(8, dtype=np.int64)
  demands[0] = 0
  cvrp = Problem(
    name="cvrp_explicit",
    dimension=8,
    problem_type="CVRP",
    edge_type="EXPLICIT",
    coordinates=None,
    distances=matrix,
    capacity=100,
    demands=demands,
  )
  strategy = LocalSearchGPUTourThreeOptAsymmetric()

  for context in (open_context, ProblemContext(cvrp, xp=np, seed=0)):
    with pytest.raises(ValueError, match="full cyclic tours"):
      strategy.improve_batch(np.arange(8, dtype=np.int32), context)
