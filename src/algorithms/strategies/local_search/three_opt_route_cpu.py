"""CPU intra-route 3-opt for `0`-delimited VRP rows (`LocalSearchCPURouteThreeOpt`, `DP18-3`).

Tour 3-opt ([three_opt.py::LocalSearchCPUTourThreeOpt](./three_opt.py)) applied to a whole VRP row would
cut the `0` delimiters and move customers between vehicles with no capacity check. This class instead
refines every route on its own: a route's customer set and load never change, the `0` positions stay
where they are, and only the order inside each run of customers is optimised, with the same seven
reconnections and the same exact deltas as the tour class.

- **Closed routes** (`return_to_depot=True`: `CVRP`, `DCVRP`): the route `[0, c_1, ..., c_s, 0]` is a
  depot-bounded tour (`"depot_route"` topology), both depots fixed.
- **Open routes** (`return_to_depot=False`: `OVRP`): the route `[0, c_1, ..., c_s]` is a fixed-start path
  with no return edge, scanned as a cycle closed by a virtual edge of cost 0 (`"open_fixed_start"`,
  `analysis-3opt.md` section 8.3), exactly as in the tour class and in `THREE_OPT_OPEN_PATH=1` on the GPU.
- **`max_route_distance` / `omega_L`**: a move is accepted when it shortens the route and its penalized
  delta is negative, through the same
  [two_opt_star_helpers.py::intra_route_penalized_delta](./two_opt_star_helpers.py) as the intra-route
  2-opt. The steepest move is chosen on the raw delta; the penalty is monotone in it for any finite
  `omega_L >= 0`, so the two orders agree, and `omega_L = inf` keeps the 2-opt gate (`inf - inf` is NaN: a
  move that leaves a route over the limit is refused).
- **`candidate_k`**: the pruned scan of the tour class runs over the route's own positions. The
  node -> position map holds only the customers of the route being refined (`-1` for the depot and for
  every customer of another route), so a nearest neighbour in another vehicle never proposes a move.
  Open routes always use the exhaustive scan, as the open-path tour class does.

Giant-Tour `(N, n - 1)` inputs are split by the configured `RouteDecoder`, refined route by route and
returned as Giant-Tours, like [two_opt_star_cpu.py::LocalSearchCPURouteTwoOptStar](./two_opt_star_cpu.py).
The CUDA twin is [three_opt_route_gpu.py::LocalSearchGPURouteThreeOpt](./three_opt_route_gpu.py).

Tie order: among equal deltas the CPU keeps the first move of a sequential scan in `(i, j, k, case)` order
(`anchor_best_exhaustive`: lowest anchor, then lowest `(j, k, case)`, case 1 before cases `2..7` of the triple
`(i, j, j + 1)`). The exhaustive GPU kernel elects the lexicographically smallest `(delta, i, j, k, case)` key
(`three_opt_route_triple_space.cuh`), so both return the same rows. With `candidate_k` the GPU anchors stay strided
over the block, and the two classes agree on the cost per route but may differ as arrays when two moves tie.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from algorithms.strategies.base import StrategyBase
from algorithms.strategies.decoding import strip_depot_delimiters
from protocols.algorithm_strategies import LocalSearchStrategy
from utils.phase_timer import time_strategy
from utils.route_helpers import restore_routes_shape, to_cpu_batch

from .three_opt import (
  ThreeOptMove,
  ThreeOptTopology,
  anchor_best_candidates,
  anchor_best_exhaustive,
  apply_three_opt_case,
  tour_cost,
)
from .two_opt_star_helpers import (
  DELTA_EPS,
  VRPSplitMode,
  intra_route_penalized_delta,
  resolve_inter_route_policies,
)

if TYPE_CHECKING:
  from protocols.problem_context import ProblemContext
  from protocols.types import Route, RouteOrRoutes
  from protocols.vrp_strategies import PenaltyPolicy, RouteDecoder

#: A route needs two customers to have any reconnection (a closed one is `[0, a, b, 0]`, `n = 4`).
_MIN_ROUTE_CUSTOMERS: int = 2


def customer_runs(row: np.ndarray) -> list[tuple[int, int]]:
  """Return the `(start, stop)` slices of every maximal run of non-zero entries in a delimited row."""
  nonzero: np.ndarray = np.asarray(row) != 0
  padded = np.concatenate(([False], nonzero, [False]))
  starts = np.flatnonzero(~padded[:-1] & padded[1:])
  stops = np.flatnonzero(padded[:-1] & ~padded[1:])
  return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


class LocalSearchCPURouteThreeOpt(StrategyBase, LocalSearchStrategy):
  """CPU intra-route 3-opt (steepest move per route and pass) for `CVRP`, `OVRP` and `DCVRP` rows."""

  def __init__(
    self,
    max_iterations: int = 10,
    candidate_k: int | None = None,
    split_mode: VRPSplitMode = "prins",
    max_matrix_dimension: int | None = None,
    penalty_policy: PenaltyPolicy | None = None,
    decoder: RouteDecoder | None = None,
  ) -> None:
    """
    Initialize the CPU intra-route 3-opt strategy.

    Args:
        max_iterations: Maximum 3-opt passes per route (one steepest move each); `0` disables refinement.
        candidate_k: Neighbour-list width `N_k`; `None` keeps the exhaustive scan, an integer must be `> 0`.
        split_mode: Split decoder for Giant-Tour inputs, `"prins"` or `"greedy"`.
        max_matrix_dimension: Dense-matrix threshold forwarded to the default decoder.
        penalty_policy: Source of `omega_L` for `max_route_distance`; defaults to `InstanceScaledPenaltyPolicy`.
        decoder: Custom `RouteDecoder` for Giant-Tour inputs.
    """
    super().__init__()
    self.max_iterations: int = max_iterations
    self.candidate_k: int | None = candidate_k
    self.split_mode: VRPSplitMode = split_mode
    self.max_matrix_dimension: int | None = max_matrix_dimension
    self.penalty_policy, self._decoder = resolve_inter_route_policies(
      split_mode=split_mode,
      max_iterations=max_iterations,
      candidate_k=candidate_k,
      max_matrix_dimension=max_matrix_dimension,
      penalty_policy=penalty_policy,
      decoder=decoder,
      use_gpu=False,
    )

  def reset_metrics(self) -> None:
    """Reset transfer counters and the underlying decoder / penalty policy state."""
    super().reset_metrics()
    for obj in (self._decoder, self.penalty_policy):
      hook = getattr(obj, "reset_metrics", None)
      if callable(hook):
        hook()

  def _warmup_impl(self, context: ProblemContext) -> None:
    """Warm up the attached decoder without mutating counters or RNG."""
    super()._warmup_impl(context)
    hook = getattr(self._decoder, "warmup", None)
    if callable(hook):
      hook(context)

  def _best_move(
    self,
    full: np.ndarray,
    dist: np.ndarray,
    candidates: np.ndarray | None,
    positions: np.ndarray,
    *,
    closed: bool,
  ) -> ThreeOptMove | None:
    """Return the steepest improving move of the route sequence `full`, or `None` at a local optimum."""
    n = len(full)
    moves: list[ThreeOptMove | None]
    if candidates is not None and closed:
      positions[full[1 : n - 1]] = np.arange(1, n - 1, dtype=np.int32)
      moves = [
        anchor_best_candidates(full, dist, candidates, positions, i, int(candidates.shape[1])) for i in range(n - 1)
      ]
      positions[full[1 : n - 1]] = -1
    else:
      topology: ThreeOptTopology = "depot_route" if closed else "open_fixed_start"
      k_max = n - 2 if closed else n - 1
      moves = [anchor_best_exhaustive(full, dist, i, k_max, topology=topology) for i in range(k_max - 1)]
    found = [move for move in moves if move is not None]
    return min(found, key=lambda move: move[0]) if found else None

  def _refine_route(
    self,
    route: np.ndarray,
    dist: np.ndarray,
    candidates: np.ndarray | None,
    positions: np.ndarray,
    *,
    closed: bool,
    max_route_distance: float | None,
    omega_l: float,
  ) -> np.ndarray:
    """Run up to `max_iterations` steepest passes on one route (customers only, no depots)."""
    full: np.ndarray = np.concatenate(([0], route, [0] if closed else [])).astype(np.int32)
    for _ in range(self.max_iterations):
      move = self._best_move(full, dist, candidates, positions, closed=closed)
      if move is None:
        break
      delta, i, j, k, case_id = move
      cur_dist = tour_cost(full, dist, has_depot_endpoints=True)
      penalized = intra_route_penalized_delta(cur_dist, delta, max_route_distance=max_route_distance, omega_l=omega_l)
      if not penalized < DELTA_EPS:
        break
      full = apply_three_opt_case(full, i, j, k, case_id)
    return full[1 : 1 + len(route)]

  def _refine_row(
    self,
    row: np.ndarray,
    dist: np.ndarray,
    candidates: np.ndarray | None,
    positions: np.ndarray,
    context: ProblemContext,
    omega_l: float,
  ) -> np.ndarray:
    """Refine every customer run of one `0`-delimited row in place of the original run."""
    out: np.ndarray = np.asarray(row, dtype=np.int32).copy()
    constraints = context.constraints
    for start, stop in customer_runs(out):
      if stop - start < _MIN_ROUTE_CUSTOMERS:
        continue
      out[start:stop] = self._refine_route(
        out[start:stop],
        dist,
        candidates,
        positions,
        closed=constraints.return_to_depot,
        max_route_distance=constraints.max_route_distance,
        omega_l=omega_l,
      )
    return out

  def improve(self, route: Route, context: ProblemContext) -> Route:
    """Improve a single 1D Giant-Tour `(dimension - 1,)` or `0`-delimited `(W,)` route."""
    return self.improve_batch(route, context)

  @time_strategy
  def improve_batch(self, routes: RouteOrRoutes, context: ProblemContext) -> RouteOrRoutes:
    """Improve a 1D route or 2D batch on CPU, accepting Giant-Tour and `0`-delimited formats."""
    batch_np, was_1d, was_gpu = to_cpu_batch(routes, copy=True)
    _, width = batch_np.shape
    if context.dimension <= 2 or self.max_iterations <= 0:
      return restore_routes_shape(batch_np, was_1d, to_gpu=was_gpu)

    n_cust = context.dimension - 1
    is_giant_tour = width == n_cust
    if is_giant_tour:
      delimited = np.asarray(self._decoder.decode_batch(batch_np, context, return_gpu=False).routes, dtype=np.int32)
    else:
      delimited = batch_np

    dist = context.get_cpu_distances().astype(np.int64, copy=False)
    candidates = context.get_cpu_candidate_list(self.candidate_k) if self.candidate_k is not None else None
    _, omega_l, _ = self.penalty_policy.weights(context)
    positions = np.full(context.dimension, -1, dtype=np.int32)

    refined = np.empty_like(delimited, dtype=np.int32)
    for idx in range(len(delimited)):
      refined[idx] = self._refine_row(delimited[idx], dist, candidates, positions, context, omega_l)

    out_np = strip_depot_delimiters(refined, n_cust) if is_giant_tour else refined
    return restore_routes_shape(out_np, was_1d, to_gpu=was_gpu)


__all__: list[str] = ["LocalSearchCPURouteThreeOpt", "customer_runs"]
