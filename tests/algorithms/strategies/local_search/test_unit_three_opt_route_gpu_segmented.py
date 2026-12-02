"""Segmented-block behaviour of `LocalSearchGPURouteThreeOpt` (`Task 18.6`, `DP18-3`).

The exhaustive kernel concatenates the triple spaces of all routes of an individual, splits them in equal contiguous
chunks over the block threads and elects each route's move with a 64-bit `(delta, lexicographic rank)` key, so the
result must not depend on the block width, on where a chunk boundary falls, or on thread timing, and it must equal
the CPU scan row for row even when many moves tie. `warmup` must also cost the same at every instance size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPURouteThreeOpt, LocalSearchGPURouteThreeOpt
from data_models.problem import Problem
from data_models.vrp_constraints import VRPConstraints
from protocols.backend import cupy_backend
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Callable


def _cupy() -> Any:
  """Return the importable CuPy module or skip the test."""
  cp: Any = cupy_backend()
  if cp is None:
    pytest.skip("CuPy is not importable")
  return cp


def _lattice_problem() -> Problem:
  """48 customers on a `4 x 4` lattice (three per site, so many zero and equal distances) and an off-lattice depot."""
  sites = [(10.0 * x, 10.0 * y) for x in range(4) for y in range(4)]
  coords = np.array([[30.0, -10.0], *[sites[i % 16] for i in range(48)]])
  dim = len(coords)
  return Problem(
    name="tie_lattice",
    dimension=dim,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dim,
    demands=np.concatenate(([0], np.ones(dim - 1, dtype=np.int64))),
    constraints=VRPConstraints(capacity=dim, max_route_distance=None, return_to_depot=True),
  )


#: Rows of the seed-3 stream that expose a tie: the pre-segmented kernel (`(i mod B, i)` order) chose another move than
#: the CPU scan on rows 141 and 164 after one pass; the first eight rows are plain tie-heavy company.
_TIE_ROWS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 141, 164)


def _lattice_batch() -> np.ndarray:
  """200 random rows of a 40-customer and an 8-customer route; only `_TIE_ROWS` are returned."""
  rng = np.random.default_rng(3)
  rows = []
  for _ in range(200):
    perm = rng.permutation(np.arange(1, 49)).astype(np.int32)
    row = np.zeros(51, dtype=np.int32)
    row[1:41] = perm[:40]
    row[42:50] = perm[40:]
    rows.append(row)
  return np.stack(rows)[list(_TIE_ROWS)]


@pytest.mark.gpu
@pytest.mark.parametrize("max_iterations", [1, 10])
@pytest.mark.parametrize("threads_per_block", [32, 256])
def test_exhaustive_rows_equal_the_cpu_rows_on_a_tie_heavy_lattice(max_iterations: int, threads_per_block: int) -> None:
  """WHAT: with many equal deltas the GPU row equals the CPU row after `max_iterations` passes, for any block width.

  WHY: the CPU keeps the first minimum in `(i, j, k, case)` order; a GPU that elects `(i mod B, i)` or by thread
  timing diverges as soon as two moves tie, and the divergence compounds over passes. EXPECTED: `array_equal` rows.
  """
  cp = _cupy()
  problem = _lattice_problem()
  batch = _lattice_batch()
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=max_iterations).improve_batch(
      batch, ProblemContext(problem, xp=np, seed=1)
    )
  )
  gpu = np.asarray(
    LocalSearchGPURouteThreeOpt(max_iterations=max_iterations, threads_per_block=threads_per_block).improve_batch(
      batch, ProblemContext(problem, xp=cp, seed=1)
    )
  )
  np.testing.assert_array_equal(gpu, cpu)


@pytest.mark.gpu
@pytest.mark.parametrize("problem_type", ["CVRP", "OVRP"])
def test_many_short_routes_cross_chunk_boundaries_and_equal_the_cpu_rows(
  make_route_instance: Callable[..., Any], problem_type: str
) -> None:
  """WHAT: 40 routes of about three customers on a 32-thread block (every chunk spans routes) equal the CPU rows.

  WHY: a chunk that starts or ends inside a route must flush each route segment into its own key and skip the routes
  that already converged. EXPECTED: `array_equal` against the CPU class, closed and open routes.
  """
  cp = _cupy()
  inst = make_route_instance(problem_type=problem_type, dimension=121, max_routes=40, rows=5, seed=11)
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=10).improve_batch(
      inst.batch, ProblemContext(inst.problem, xp=np, seed=1)
    )
  )
  gpu = np.asarray(
    LocalSearchGPURouteThreeOpt(max_iterations=10, threads_per_block=32).improve_batch(
      inst.batch, ProblemContext(inst.problem, xp=cp, seed=1)
    )
  )
  np.testing.assert_array_equal(gpu, cpu)


class _ProbeSpy(LocalSearchGPURouteThreeOpt):
  """Records the batches `improve_batch` receives so a test can read what `warmup` launched."""

  def __init__(self) -> None:
    super().__init__(max_iterations=2)
    self.seen: list[np.ndarray] = []

  def improve_batch(self, routes: Any, context: ProblemContext) -> Any:
    self.seen.append(np.asarray(routes.get()).copy())
    return super().improve_batch(routes, context)


def _longest_run(row: np.ndarray) -> int:
  """Longest maximal run of non-zero entries of one delimited row."""
  best = run = 0
  for value in row:
    run = run + 1 if value != 0 else 0
    best = max(best, run)
  return best


@pytest.mark.gpu
@pytest.mark.parametrize("n_cust", [20, 90])
def test_warmup_probe_is_a_minimal_route_whatever_the_instance_size(
  make_route_instance: Callable[..., Any], n_cust: int
) -> None:
  """WHAT: `warmup` launches the kernel on a route of two customers, not on one route holding every customer.

  WHY: a route scan is `O(m^3)`; the former probe held all `n` customers and cost 82.6 ms at `n = 100` and 731.3 ms
  at `n = 300` before the first generation. EXPECTED: one probe row, longest route `== 2`, the same for every `n`.
  """
  cp = _cupy()
  inst = make_route_instance(dimension=n_cust + 1, rows=1, max_routes=2, seed=4)
  spy = _ProbeSpy()
  spy.warmup(ProblemContext(inst.problem, xp=cp, seed=0))
  assert len(spy.seen) == 1
  assert spy.seen[0].shape[0] == 1
  assert _longest_run(spy.seen[0][0]) == 2


@pytest.mark.gpu
def test_matrix_and_coordinate_launches_use_separate_specialisations() -> None:
  """WHAT: a dense-matrix launch compiles `THREE_OPT_MATRIX_ONLY=1`, an on-the-fly launch keeps the runtime branch.

  WHY: the matrix kernel drops the coordinate metric code from nine lookups per triple (fewer registers, more resident
  warps); a coordinate launch must never run it. EXPECTED: kernel cache keys `(0, True)` and `(0, False)`, same rows.
  """
  cp = _cupy()
  rng = np.random.default_rng(5)
  coords = rng.uniform(0.0, 100.0, size=(31, 2))
  problem = Problem(
    name="spec_keys",
    dimension=31,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=31,
    demands=np.concatenate(([0], np.ones(30, dtype=np.int64))),
    constraints=VRPConstraints(capacity=31),
  )
  row = np.zeros((1, 33), dtype=np.int32)
  row[0, 1:16] = rng.permutation(np.arange(1, 16))
  row[0, 17:32] = rng.permutation(np.arange(16, 31))
  ctx = ProblemContext(problem, xp=cp, seed=0)
  dense = LocalSearchGPURouteThreeOpt(max_iterations=10)
  sparse = LocalSearchGPURouteThreeOpt(max_iterations=10, max_matrix_dimension=3)
  out_dense: Any = dense.improve_batch(cp.asarray(row), ctx)
  out_sparse: Any = sparse.improve_batch(cp.asarray(row), ctx)
  assert set(dense._kernels) == {(0, True)}
  assert set(sparse._kernels) == {(0, False)}
  np.testing.assert_array_equal(out_dense.get(), out_sparse.get())


def _short_routes_problem_and_batch(n_cust: int, route_len: int, rows: int, seed: int) -> tuple[Problem, np.ndarray]:
  """`n_cust` customers cut into routes of `route_len`, `rows` random rows, and the matching closed `CVRP`."""
  rng = np.random.default_rng(seed)
  dim = n_cust + 1
  coords = rng.uniform(0.0, 100.0, size=(dim, 2))
  coords[0] = [50.0, 50.0]
  problem = Problem(
    name=f"beyond_rank_field_{n_cust}",
    dimension=dim,
    problem_type="CVRP",
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dim,
    demands=np.concatenate(([0], np.ones(dim - 1, dtype=np.int64))),
    constraints=VRPConstraints(capacity=dim),
  )
  routes = n_cust // route_len
  batch = np.zeros((rows, n_cust + routes + 1), dtype=np.int32)
  for row in batch:
    customers = rng.permutation(np.arange(1, dim)).astype(np.int32)
    for r in range(routes):
      start = 1 + r * (route_len + 1)
      row[start : start + route_len] = customers[r * route_len : (r + 1) * route_len]
  return problem, batch


@pytest.mark.gpu
@pytest.mark.parametrize("hybrid_threshold", [None, 4])
def test_instances_beyond_1476_customers_equal_the_cpu_rows(hybrid_threshold: int | None) -> None:
  """WHAT: a 1600-customer instance of routes of 10 is refined and returns the CPU rows, warp-only and hybrid.

  WHY: the rank of a move depends on the route length (10 here), not on the instance size; the former 32-bit election
  key made the host reject every instance with `n_cust > 1476`. EXPECTED: no `ValueError`, `array_equal` rows.
  """
  cp = _cupy()
  problem, batch = _short_routes_problem_and_batch(1600, 10, rows=2, seed=21)
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=10).improve_batch(batch, ProblemContext(problem, xp=np, seed=1))
  )
  gpu = np.asarray(
    LocalSearchGPURouteThreeOpt(
      max_iterations=10, threads_per_block=64, hybrid_threshold=hybrid_threshold
    ).improve_batch(batch, ProblemContext(problem, xp=cp, seed=1))
  )
  np.testing.assert_array_equal(gpu, cpu)
  assert not np.array_equal(cpu, batch), "the instance must give the scan something to improve"


@pytest.mark.gpu
@pytest.mark.slow
def test_one_route_beyond_the_old_rank_field_elects_the_same_moves_in_warp_and_block() -> None:
  """WHAT: one route of 1500 customers (`8 * C(1501, 3)` exceeds `2^32`) gives identical rows with the warp-only
  election and with the block-cooperative two-stage election.

  WHY: the two paths share no election code (`__shfl_xor_sync` on the `(delta, rank, case)` tuple versus an
  `atomicMin` on the delta, then on the 64-bit rank of the minima); a packed 32-bit rank would corrupt the tie order
  of one of them. EXPECTED: equal rows and a cost lower than the input (the CPU twin is `O(K^3)` per pass, too slow).
  """
  cp = _cupy()
  problem, batch = _short_routes_problem_and_batch(1500, 1500, rows=1, seed=22)
  ctx = ProblemContext(problem, xp=cp, seed=1)
  warp = np.asarray(LocalSearchGPURouteThreeOpt(max_iterations=2).improve_batch(batch, ctx))
  block = np.asarray(LocalSearchGPURouteThreeOpt(max_iterations=2, hybrid_threshold=32).improve_batch(batch, ctx))
  np.testing.assert_array_equal(block, warp)
  dist = ProblemContext(problem, xp=np, seed=1).get_cpu_distances().astype(np.int64)
  assert dist[warp[0, :-1], warp[0, 1:]].sum() < dist[batch[0, :-1], batch[0, 1:]].sum()


@pytest.mark.gpu
@pytest.mark.parametrize("hybrid_threshold", [1, 8, 64])
@pytest.mark.parametrize(("closed", "limit"), [(True, None), (False, None), (True, 150.0)])
def test_hybrid_rows_equal_the_warp_only_and_the_cpu_rows(
  make_route_instance: Callable[..., Any], hybrid_threshold: int, closed: bool, limit: float | None
) -> None:
  """WHAT: `hybrid_threshold` only moves routes between the warp and the block; the rows equal the CPU rows.

  WHY: thresholds 1 and 64 put every route of the instance (3 to 40 customers) on the block and on the warp side,
  8 splits them; the move set, tie order and `max_route_distance` gate must not depend on who computes a pass.
  EXPECTED: `array_equal` against the CPU class and against `hybrid_threshold=None`.
  """
  cp = _cupy()
  inst = make_route_instance(
    problem_type="CVRP" if closed else "OVRP", dimension=121, max_routes=6, rows=5, seed=17, max_route_distance=limit
  )
  cpu = np.asarray(
    LocalSearchCPURouteThreeOpt(max_iterations=10).improve_batch(
      inst.batch, ProblemContext(inst.problem, xp=np, seed=1)
    )
  )
  ctx = ProblemContext(inst.problem, xp=cp, seed=1)
  hybrid = np.asarray(
    LocalSearchGPURouteThreeOpt(
      max_iterations=10, threads_per_block=64, hybrid_threshold=hybrid_threshold
    ).improve_batch(inst.batch, ctx)
  )
  warp_only = np.asarray(
    LocalSearchGPURouteThreeOpt(max_iterations=10, threads_per_block=64).improve_batch(inst.batch, ctx)
  )
  np.testing.assert_array_equal(hybrid, cpu)
  np.testing.assert_array_equal(warp_only, cpu)


@pytest.mark.parametrize("value", [0, -3, True, 2.5, "8"])
def test_hybrid_threshold_must_be_a_positive_integer_or_none(value: Any) -> None:
  """WHAT: `hybrid_threshold` rejects zero, negatives, booleans and non-integers; `None` and `8` are accepted.

  WHY: `0` would silently mean "block only" and `True` would silently become `1`; the split point is a measured
  choice, never a coerced one. EXPECTED: `ValueError` naming `hybrid_threshold`.
  """
  with pytest.raises(ValueError, match="hybrid_threshold"):
    LocalSearchGPURouteThreeOpt(hybrid_threshold=value)
  assert LocalSearchGPURouteThreeOpt(hybrid_threshold=None).hybrid_threshold is None
  assert LocalSearchGPURouteThreeOpt(hybrid_threshold=8).hybrid_threshold == 8
