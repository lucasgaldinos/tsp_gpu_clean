"""Candidate-list mode of the 3-opt strategies: case-1 seeding and the inert `skip_redundant_two_opt_cases` (`DP18-5`).

In candidate mode (`analysis-3opt.md` section 3.2) case 1 is the only source of 2-opt moves and
the per-triple cases 2 and 3 are never evaluated, so the flag must not change any array.
Pure 3-opt cases reach the same cycle as a 2-opt move through degenerate segments, so the COST
never reveals a scan that stopped seeding case 1; the returned ARRAY does, because the pure
case writes the mirror.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPUTourThreeOpt, LocalSearchGPUTourThreeOpt
from data_models.problem import Problem
from protocols.backend import BackendModule, require_gpu
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from algorithms.strategies.local_search import ThreeOptGPUMode

_FLAGS: list[bool] = [False, True]


def _route_cost(route: list[int], matrix: np.ndarray) -> int:
  """Recompute the cost of a cyclic tour edge by edge, wrap-around included."""
  return sum(int(matrix[route[k], route[(k + 1) % len(route)]]) for k in range(len(route)))


def _random_euclidean_context(n: int, seed: int, xp: BackendModule) -> tuple[ProblemContext, np.ndarray]:
  """Return a random `EUC_2D` context and a random cyclic tour for it."""
  rng = np.random.default_rng(seed)
  problem = Problem(
    name=f"rand_{n}_{seed}",
    dimension=n,
    problem_type="TSP",
    edge_type="EUC_2D",
    coordinates=rng.random((n, 2)) * 1000.0,
    distances=None,
    capacity=None,
    demands=None,
  )
  return ProblemContext(problem, xp=xp, seed=1), rng.permutation(n).astype(np.int32)


def _best_candidate_two_opt_moves(
  route: np.ndarray, context: ProblemContext, candidate_k: int
) -> tuple[int, list[list[int]]]:
  """Return `(cost, arrays)` of the best improving 2-opt moves that add an edge `(a, v1)`, `v1` in `N_k(a)`.

  Case 1 reverses `t[i + 1 .. p1]` for `v1 = t[p1]`, `p1 > i + 1`, skipping the cut that keeps the
  cycle. `arrays` lists every move reaching the minimum, in anchor order; it is empty when none improves.
  """
  matrix = context.get_cpu_distances()
  table = context.get_cpu_candidate_list(candidate_k)
  tour = [int(v) for v in route]
  n = len(tour)
  position = {city: idx for idx, city in enumerate(tour)}
  best = _route_cost(tour, matrix)
  arrays: list[list[int]] = []
  for i, a in enumerate(tour[:-1]):
    for v1 in table[a]:
      p1 = position[int(v1)]
      if p1 > i + 1 and not (i == 0 and p1 == n - 1):
        moved = tour[: i + 1] + tour[i + 1 : p1 + 1][::-1] + tour[p1 + 1 :]
        cost = _route_cost(moved, matrix)
        if cost < best:
          best, arrays = cost, [moved]
        elif cost == best and arrays:
          arrays.append(moved)
  return best, arrays


def _assert_candidate_pass_realises_two_opt(
  got: list[int], context: ProblemContext, route: np.ndarray, candidate_k: int, label: str
) -> None:
  """Assert the candidate-mode pass is never worse than the best candidate 2-opt move, array included."""
  matrix = context.get_cpu_distances()
  best, arrays = _best_candidate_two_opt_moves(route, context, candidate_k)
  cost = _route_cost(got, matrix)
  assert cost <= best, label
  if arrays and cost == best:
    assert got in arrays, f"{label}: the pass ties a candidate 2-opt move but returns another array"


@pytest.mark.parametrize("n", [10, 14, 20])
def test_cpu_candidate_pass_realises_the_best_candidate_two_opt_move(n: int) -> None:
  """WHAT: one CPU candidate-mode pass (`candidate_k=3`) on 100 random instances versus the best 2-opt move.

  WHY: a scan that stopped seeding case 1 (mutant: case 1 disabled) still reaches the same cycle
  through pure 3-opt cases, but writes its mirror array; only the array comparison notices.

  EXPECTED: the pass never ends above the best 2-opt result, and when it ties it the array is
  one of the 2-opt arrays reaching that cost. The array clause is an empirical property of these
  fixed instances, not a general law: a pure 3-opt tie at a smaller anchor could legitimately win.
  """
  for seed in range(100):
    context, route = _random_euclidean_context(n, seed, np)
    got = [
      int(v) for v in LocalSearchCPUTourThreeOpt(max_iterations=1, mode="best", candidate_k=3).improve(route, context)
    ]
    _assert_candidate_pass_realises_two_opt(got, context, route, 3, f"n={n} seed={seed}")


@pytest.mark.gpu
@pytest.mark.parametrize("n", [10, 14, 20])
@pytest.mark.parametrize("mode", ["batch", "naive"])
def test_gpu_candidate_pass_realises_the_best_candidate_two_opt_move(mode: ThreeOptGPUMode, n: int) -> None:
  """WHAT: the CPU candidate-mode 2-opt property on the GPU `batch` / `naive` kernels, 100 instances each.

  WHY: the kernel seeds case 1 in `three_opt_scan_candidates_at`; its mutant must fail here or in
  the frozen-copy parity test.

  EXPECTED: same as the CPU test.
  """
  cp = require_gpu()
  for seed in range(100):
    context, route = _random_euclidean_context(n, seed, cp)
    strategy = LocalSearchGPUTourThreeOpt(max_iterations=1, mode=mode, candidate_k=3)
    got = [int(v) for v in np.asarray(strategy.improve(route, context))]
    _assert_candidate_pass_realises_two_opt(got, context, route, 3, f"n={n} seed={seed} mode={mode}")


def test_cpu_flag_has_no_effect_while_candidate_lists_are_active(burma14_problem: Problem) -> None:
  """WHAT: `candidate_k=5` on `burma14` with the flag on and off, three passes.

  WHY: the candidate scan never evaluates per-triple cases 2 and 3, so the flag must not change
  the array, and it must not raise.

  EXPECTED: identical arrays for all 16 tours.
  """
  context = ProblemContext(burma14_problem, xp=np, seed=1)
  rng = np.random.default_rng(123)
  tours = np.stack([rng.permutation(burma14_problem.dimension) for _ in range(16)]).astype(np.int32)
  outputs = [
    np.asarray(
      LocalSearchCPUTourThreeOpt(max_iterations=3, candidate_k=5, skip_redundant_two_opt_cases=flag).improve_batch(
        tours, context
      )
    )
    for flag in _FLAGS
  ]
  assert np.array_equal(outputs[0], outputs[1])


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["batch", "multi_move", "naive"])
def test_gpu_flag_has_no_effect_while_candidate_lists_are_active(
  mode: ThreeOptGPUMode, burma14_problem: Problem
) -> None:
  """WHAT: `candidate_k=5` on `burma14` with the flag on and off, three passes, every GPU mode.

  WHY: same contract as the CPU test; also proves the compile-time specialisation changes nothing
  in the candidate scan.

  EXPECTED: identical arrays for all 16 tours.
  """
  context = ProblemContext(burma14_problem, xp=require_gpu(), seed=1)
  rng = np.random.default_rng(123)
  tours = np.stack([rng.permutation(burma14_problem.dimension) for _ in range(16)]).astype(np.int32)
  outputs = [
    np.asarray(
      LocalSearchGPUTourThreeOpt(
        max_iterations=3, mode=mode, candidate_k=5, skip_redundant_two_opt_cases=flag
      ).improve_batch(tours, context)
    )
    for flag in _FLAGS
  ]
  assert np.array_equal(outputs[0], outputs[1])
