"""GPU directed 2-opt on `ATSP` and the `ValueError` guard of the symmetric GPU class (`DP18-9`, `BUG-140`).

The three kernels (`batch`, `multi_move`, `naive`) are the symmetric sources compiled with
`-DTWO_OPT_DIRECTED=1`. The oracle is the full tour cost recomputed from the matrix
(`tests/conftest.py::directed_tour_cost`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import (
  LocalSearchCPUTourTwoOptAsymmetric,
  LocalSearchGPUTourTwoOpt,
  LocalSearchGPUTourTwoOptAsymmetric,
)
from data_models.problem import Problem
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Callable

  from algorithms.strategies.local_search import TwoOptGPUMode

GPU_MODES: list[TwoOptGPUMode] = ["batch", "multi_move", "naive"]
#: `70` spans two scan chunks of the 64-thread block; `40` with a tiny tile budget takes the tiled path.
CASES: list[tuple[int, int, int]] = [
  (5, 0, 11_520),
  (8, 1, 11_520),
  (13, 2, 11_520),
  (24, 3, 11_520),
  (70, 4, 11_520),
  (40, 5, 16),
]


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


def _batch(n: int, seed: int, rows: int = 4) -> np.ndarray:
  """`rows` random permutations of `n` cities."""
  return np.stack([np.random.default_rng(seed * 100 + r).permutation(n) for r in range(rows)]).astype(np.int32)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["batch", "naive"])
@pytest.mark.parametrize(("n", "seed", "shared"), CASES)
def test_steepest_move_delta_equals_recomputed_directed_cost(
  mode: TwoOptGPUMode,
  n: int,
  seed: int,
  shared: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: One `batch`/`naive` pass applies the steepest move, priced as the recomputed cost change.

  WHY: The kernel delta adds the in-segment flip `G_q - G_{p+1}` built by a block scan; a wrong
  scan, a wrong index or a skipped pair would pick another move or change the cost differently.
  EXPECTED: per route, new cost = old cost + min over all pairs of the recomputed change (if negative).
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  routes = _batch(n, seed)
  strategy = LocalSearchGPUTourTwoOptAsymmetric(max_iterations=1, mode=mode, max_shared_tour_cities=shared)

  improved = np.asarray(strategy.improve_batch(routes, context))

  for before, after in zip(routes, improved, strict=True):
    assert sorted(after.tolist()) == list(range(n))
    expected = min(_best_oracle_delta(before, matrix, directed_tour_cost), 0)
    assert directed_tour_cost(after, matrix) - directed_tour_cost(before, matrix) == expected


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize(("n", "seed", "shared"), CASES[:5])
def test_every_mode_descends_to_a_directed_local_optimum(
  mode: TwoOptGPUMode,
  n: int,
  seed: int,
  shared: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Repeated one-pass launches strictly lower the recomputed directed cost and stop at an optimum.

  WHY: Covers `multi_move`, whose accepted moves must stay additive, and any mispriced pair.
  EXPECTED: cost strictly decreases for every changing route; the final tours have no improving pair.
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  routes = _batch(n, seed, rows=3)
  strategy = LocalSearchGPUTourTwoOptAsymmetric(max_iterations=1, mode=mode, max_shared_tour_cities=shared)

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
    pytest.fail("directed GPU 2-opt did not converge")

  for tour in routes:
    assert _best_oracle_delta(tour, matrix, directed_tour_cost) >= 0


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
def test_bug_124_flip_cost_cancels_the_symmetric_gain(
  mode: TwoOptGPUMode,
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: Six cities with two one-way arcs (+10): the symmetric gain -20 is really 0.

  WHY: `BUG-140`; the reversal of `tour[1:4]` flips arcs `1->2` and `2->3`, each 10 dearer reversed.
  EXPECTED: the kernel never applies that move; the recomputed cost never rises.
  """
  matrix = np.full((6, 6), 50, dtype=np.int32)
  np.fill_diagonal(matrix, 0)
  matrix[0, 1] = matrix[1, 0] = 30
  matrix[3, 4] = matrix[4, 3] = 30
  matrix[0, 3] = matrix[3, 0] = 20
  matrix[1, 4] = matrix[4, 1] = 20
  matrix[2, 1] = matrix[3, 2] = 60
  tour = np.arange(6, dtype=np.int32)
  context = make_explicit_context(matrix, "ATSP")

  improved = np.asarray(
    LocalSearchGPUTourTwoOptAsymmetric(max_iterations=1, mode=mode).improve_batch(tour[np.newaxis, :], context)
  )[0]

  assert directed_tour_cost(_reverse(tour, 0, 3), matrix) == directed_tour_cost(tour, matrix)
  assert not np.array_equal(improved, _reverse(tour, 0, 3))
  assert directed_tour_cost(improved, matrix) - directed_tour_cost(tour, matrix) == min(
    _best_oracle_delta(tour, matrix, directed_tour_cost), 0
  )


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
@pytest.mark.parametrize(("n", "seed", "shared"), [(9, 0, 11_520), (30, 1, 11_520), (50, 2, 16)])
def test_symmetric_matrix_gives_the_same_arrays_as_the_symmetric_class(
  mode: TwoOptGPUMode,
  n: int,
  seed: int,
  shared: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: On a symmetric matrix the Asymmetric and symmetric GPU classes return equal arrays.

  WHY: `G` is zero there and the extra pair `(0, n - 1)` has delta 0, which `delta < best` never takes,
  so the scan order and every selection coincide.
  EXPECTED: bit-identical routes after up to 20 passes.
  """
  raw = make_asymmetric_matrix(n, seed)
  matrix = np.minimum(raw, raw.T).astype(np.int32)
  context = make_explicit_context(matrix, "TSP", seed)
  routes = _batch(n, seed)

  directed = LocalSearchGPUTourTwoOptAsymmetric(max_iterations=20, mode=mode, max_shared_tour_cities=shared)
  symmetric = LocalSearchGPUTourTwoOpt(max_iterations=20, mode=mode, max_shared_tour_cities=shared)

  assert np.array_equal(
    np.asarray(directed.improve_batch(routes, context)), np.asarray(symmetric.improve_batch(routes, context))
  )


@pytest.mark.gpu
@pytest.mark.parametrize(("n", "seed"), [(8, 0), (24, 1), (70, 2)])
def test_gpu_batch_matches_cpu_best_cost_after_one_pass(
  n: int,
  seed: int,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
  directed_tour_cost: Callable[[np.ndarray, np.ndarray], int],
) -> None:
  """WHAT: CPU `best` and GPU `batch` apply a steepest move of the same recomputed gain.

  WHY: CPU/GPU parity on the directed neighbourhood. EXPECTED: equal costs per route (tours may differ on ties).
  """
  matrix = make_asymmetric_matrix(n, seed)
  context = make_explicit_context(matrix, "ATSP", seed)
  routes = _batch(n, seed)

  gpu = np.asarray(LocalSearchGPUTourTwoOptAsymmetric(max_iterations=1, mode="batch").improve_batch(routes, context))
  cpu = np.asarray(LocalSearchCPUTourTwoOptAsymmetric(max_iterations=1, mode="best").improve_batch(routes, context))

  assert [directed_tour_cost(t, matrix) for t in gpu] == [directed_tour_cost(t, matrix) for t in cpu]


@pytest.mark.gpu
def test_candidate_k_falls_back_to_the_exhaustive_scan(
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `candidate_k` is accepted and ignored (decision (b) of `DP18-9`). EXPECTED: same routes."""
  matrix = make_asymmetric_matrix(16, 3)
  context = make_explicit_context(matrix, "ATSP")
  routes = _batch(16, 3)

  plain = LocalSearchGPUTourTwoOptAsymmetric(max_iterations=20).improve_batch(routes, context)
  pruned = LocalSearchGPUTourTwoOptAsymmetric(max_iterations=20, candidate_k=4).improve_batch(routes, context)

  assert np.array_equal(np.asarray(plain), np.asarray(pruned))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", GPU_MODES)
def test_symmetric_gpu_class_rejects_atsp(
  mode: TwoOptGPUMode,
  make_asymmetric_matrix: Callable[..., np.ndarray],
  make_explicit_context: Callable[..., ProblemContext],
) -> None:
  """WHAT: `LocalSearchGPUTourTwoOpt` raises `ValueError` when the context declares `ATSP`.

  WHY: Today it accepts ATSP silently and misprices the moves (`BUG-140`); this test fails on that code.
  EXPECTED: `ValueError` naming the Asymmetric variant, whatever the matrix values.
  """
  matrix = make_asymmetric_matrix(8, 0)
  context = make_explicit_context(np.minimum(matrix, matrix.T).astype(np.int32), "ATSP")

  with pytest.raises(ValueError, match="Asymmetric"):
    LocalSearchGPUTourTwoOpt(mode=mode).improve_batch(np.arange(8, dtype=np.int32), context)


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
  strategy = LocalSearchGPUTourTwoOptAsymmetric()

  for context in (open_context, ProblemContext(cvrp, xp=np, seed=0)):
    with pytest.raises(ValueError, match="full cyclic tours"):
      strategy.improve_batch(np.arange(8, dtype=np.int32), context)
