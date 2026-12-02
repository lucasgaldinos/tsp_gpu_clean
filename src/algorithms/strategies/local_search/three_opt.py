"""
3-opt local search for single tours: CPU strategy and the exact-delta reference helpers.

`LocalSearchCPUTourThreeOpt` is the deterministic CPU twin of
[three_opt_gpu.py::LocalSearchGPUTourThreeOpt](./three_opt_gpu.py). It walks the same
neighbourhood (three 2-opt and four pure 3-opt reconnections per cut triple, `DP18-2`),
so a CPU/GPU disagreement can only come from the kernel, never from a different move set.

Topology comes from [route_helpers.py::resolve_route_topology](../../../utils/route_helpers.py)
through `three_opt_topology`: a cyclic tour (`TSP`, `(0, n)`), one depot-bounded route
(`tour[0] == tour[-1]`, both ends fixed), or an open path (`return_to_depot=False`). An open
path has no wrap-around edge, so it is optimised as a cycle closed by a virtual edge of cost 0
(`analysis-3opt.md` section 8.3): with `k = n - 1` every distance to `f` is 0, and a free start
(`tour[0]` may move) adds the anchor `i = -1` whose `a` is virtual too. The cycle and the
depot-bounded scans are untouched; the virtual-city reduction is the test oracle.

References:
    - Lin, S. (1965). "Computer Solutions of the Traveling Salesman Problem."
      Bell System Technical Journal, 44(10), 2245-2269.
    - Bentley, J. L. (1992). "Fast Algorithms for Geometric Traveling Salesman
      Problems." ORSA Journal on Computing, 4(4), 387-411.
    - Johnson, D. S., & McGeoch, L. A. (1997). "The Traveling Salesman Problem:
      A Case Study in Local Optimization." Local Search in Combinatorial Optimization.
    - Rocki, K., & Suda, R. (2013). "High Performance GPU Accelerated Local
      Optimization in TSP." IEEE IPDPSW, pp. 1788-1796.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, override

import numpy as np

from protocols.algorithm_strategies import LocalSearchStrategy
from utils.phase_timer import time_strategy
from utils.route_helpers import (
  candidate_lists_admissible,
  inverse_positions,
  resolve_route_topology,
  restore_routes_shape,
  to_cpu_batch,
)

from ..base import StrategyBase
from .directed_helpers import directed_flip_prefix, reject_atsp, require_full_cyclic_tour

if TYPE_CHECKING:
  from protocols.problem_context import ProblemContext
  from protocols.types import Route, RouteOrRoutes

type ThreeOptCPUMode = Literal["best", "multi_move"]
"""Acceptance rule: one steepest move per pass, or every mutually disjoint improving move."""

type ThreeOptMove = tuple[int, int, int, int, int]
"""`(delta, i, j, k, case_id)`: cuts remove edges `(i, i + 1)`, `(j, j + 1)`, `(k, k + 1)`."""

type ThreeOptTopology = Literal["cycle", "depot_route", "open_fixed_start", "open_free_start"]
"""Scan topology: wrap-around cycle, depot-bounded route, open path with `tour[0]` fixed or free."""

_CPU_MODES: frozenset[str] = frozenset({"best", "multi_move"})

#: Sentinel larger than any feasible delta, marking cases invalid at a cut triple.
_INVALID_DELTA: int = 1 << 60


def three_opt_topology(context: ProblemContext) -> ThreeOptTopology:
  """Map the context's route topology onto the 3-opt scan variant (CPU and GPU share it).

  `resolve_route_topology` answers `(has_depot_endpoints, is_cyclic, fixed_start)`. An open path
  (neither depot-bounded nor cyclic) keeps `tour[0]` in place when `fixed_start` (an open VRP
  route starts at the depot) and otherwise lets it move (an open `TSP`/`ATSP` path has both
  ends free).
  """
  has_depot_endpoints, is_cyclic, fixed_start = resolve_route_topology(context)
  if has_depot_endpoints:
    return "depot_route"
  if is_cyclic:
    return "cycle"
  return "open_fixed_start" if fixed_start else "open_free_start"


def tour_cost(tour: np.ndarray, distances: np.ndarray, *, has_depot_endpoints: bool = False) -> int:
  """Return the exact integer cost of a cyclic tour, or of an edge sequence without wrap-around.

  `has_depot_endpoints=True` sums the `n - 1` consecutive edges: a depot-bounded route or an open path.

  Independent of the move deltas: tests use it as the oracle that every applied move
  changed the tour cost by exactly the delta that selected it.
  """
  n = len(tour)
  if n < 2:
    return 0
  nodes = np.asarray(tour, dtype=np.intp)
  successors = nodes[1:] if has_depot_endpoints else np.roll(nodes, -1)
  heads = nodes[:-1] if has_depot_endpoints else nodes
  return int(distances[heads, successors].sum(dtype=np.int64))


def three_opt_delta(
  tour: np.ndarray,
  distances: np.ndarray,
  i: int,
  j: int,
  k: int,
  case_id: int,
  prefix: np.ndarray | None = None,
) -> int:
  """Return the exact cost change of reconnection `case_id` (`1..7`) at cuts `(i, j, k)`.

  The cuts remove `(a, b) = (tour[i], tour[i + 1])`, `(c, d) = (tour[j], tour[j + 1])` and
  `(e, f) = (tour[k], tour[(k + 1) % n])` for `0 <= i < j < k < n`; case 1 is the pure 2-opt
  sentinel `i < j == k`. With S1 = `tour[i + 1 .. j]` and S2 = `tour[j + 1 .. k]`
  (primes mark reversal), the new tours read:

    1. `a S1' S2  f`    2. `a S1  S2' f`    3. `a S2' S1' f`    4. `a S1' S2' f`
    5. `a S2  S1  f`    6. `a S2  S1' f`    7. `a S2' S1  f`

  Without `prefix` the matrix is assumed symmetric. With `prefix` (`directed_flip_prefix`,
  `DP18-9`) the delta is directed: the new arcs follow the travelled direction (case 5 reads
  `e -> b`, case 6 `e -> c`, case 7 `d -> b`) and every segment that ends up reversed adds its
  flip cost `G_y - G_x`: S1 for cases 1, 4, 6; S2 for 2, 4, 7; the block `tour[i + 1 .. k]`
  for case 3; nothing for case 5.
  """
  n = len(tour)
  a, b = int(tour[i]), int(tour[i + 1])
  c, d = int(tour[j]), int(tour[(j + 1) % n])
  directed = prefix is not None
  g = prefix if prefix is not None else np.zeros(n, dtype=np.int64)
  flip_s1 = int(g[j] - g[i + 1])
  if case_id == 1:
    return int(distances[a, c]) + int(distances[b, d]) - int(distances[a, b]) - int(distances[c, d]) + flip_s1

  e, f = int(tour[k]), int(tour[(k + 1) % n])
  d_ab, d_cd, d_ef = int(distances[a, b]), int(distances[c, d]), int(distances[e, f])
  old3 = d_ab + d_cd + d_ef
  flip_s2 = int(g[k] - g[j + 1])
  if case_id == 2:
    return int(distances[c, e]) + int(distances[d, f]) - d_cd - d_ef + flip_s2
  if case_id == 3:
    return int(distances[a, e]) + int(distances[b, f]) - d_ab - d_ef + int(g[k] - g[i + 1])
  if case_id == 4:
    return int(distances[a, c]) + int(distances[b, e]) + int(distances[d, f]) - old3 + flip_s1 + flip_s2
  if case_id == 5:
    d_eb = int(distances[e, b] if directed else distances[b, e])
    return int(distances[a, d]) + d_eb + int(distances[c, f]) - old3
  if case_id == 6:
    d_ec = int(distances[e, c] if directed else distances[c, e])
    return int(distances[a, d]) + d_ec + int(distances[b, f]) - old3 + flip_s1
  if case_id == 7:
    d_db = int(distances[d, b] if directed else distances[b, d])
    return int(distances[a, e]) + d_db + int(distances[c, f]) - old3 + flip_s2
  raise ValueError(f"Invalid 3-opt case_id {case_id}; expected 1..7")


def apply_three_opt_case(tour: np.ndarray, i: int, j: int, k: int, case_id: int) -> np.ndarray:
  """Return a copy of `tour` with reconnection `case_id` applied at cuts `(i, j, k)`.

  Uses the same three in-place reversals as `three_opt_apply_reconnection` in
  `three_opt_common.cuh` (step 1 on S1, step 2 on S2, step 3 on S1 + S2), so host and
  device realise every case through one decomposition.
  """
  result = np.asarray(tour, dtype=np.int32).copy()
  start = i + 1
  if case_id in (1, 4, 5, 7):
    result[start : j + 1] = result[start : j + 1][::-1]
  if case_id in (2, 4, 5, 6):
    result[j + 1 : k + 1] = result[j + 1 : k + 1][::-1]
  if case_id in (3, 5, 6, 7):
    result[start : k + 1] = result[start : k + 1][::-1]
  return result


def _canonical_cuts(i: int, j_cyc: int, k_cyc: int, cyc_case: int) -> tuple[int, int, int, int]:
  """Map pure 3-opt cuts given in cyclic order onto sorted cuts `i0 < j0 < k0` and their case.

  Rotating the three cut points permutes cases `{4, 6, 7}` cyclically and fixes case 5
  (the `C_3` rotation isomorphism), which is how the candidate scan reaches a move from
  whichever of its three removed edges it was anchored at.
  """
  if i < j_cyc < k_cyc:
    return i, j_cyc, k_cyc, cyc_case
  if k_cyc < i < j_cyc:
    return k_cyc, i, j_cyc, {4: 6, 6: 7, 7: 4}.get(cyc_case, 5)
  return j_cyc, k_cyc, i, {4: 7, 7: 6, 6: 4}.get(cyc_case, 5)


def _cyclic_proposals(i: int, p1: int, p2: int, n: int) -> list[tuple[int, int, int, int]]:
  """Return the `(i, j_cyc, k_cyc, case)` pure 3-opt moves adding `(a, tour[p1])`, `(b, tour[p2])`."""
  rel1, rel2 = (p1 - i) % n, (p2 - i) % n
  p1_prev, p2_prev = (p1 - 1) % n, (p2 - 1) % n
  if rel1 >= 2 and rel1 < rel2:
    return [(i, p1, p2, 4), (i, p1_prev, p2, 5), (i, p1_prev, p2_prev, 6)]
  if rel1 >= 2 and rel1 == rel2:
    return [(i, p1_prev, p1, 5)]
  if rel2 >= 2 and rel2 < rel1:
    return [(i, p2_prev, p1, 7)]
  return []


def anchor_best_exhaustive(
  tour: np.ndarray,
  dist: np.ndarray,
  i: int,
  k_max: int,
  *,
  topology: ThreeOptTopology,
  skip_redundant_two_opt_cases: bool = False,
  prefix: np.ndarray | None = None,
) -> ThreeOptMove | None:
  """Return the steepest improving move whose first cut is `i`, scanning every `(j, k, case)`.

  The `k` axis is vectorised, so one anchor costs `O(n)` NumPy calls instead of `O(n^2)`
  Python evaluations. Ties resolve to the lowest `(j, k, case)`: case 1 (at `k = j`) precedes
  the `k` loop, and within one `(j, k)` the cases run `2..7`. With `skip_redundant_two_opt_cases`
  the per-triple cases 2 and 3 are masked out; case 1 stays.

  With `prefix` (`directed_flip_prefix`, `DP18-9`) the deltas are directed: cases 5, 6 and 7 read
  `e -> b`, `e -> c` and `d -> b`, every reversed segment adds its flip cost (S1 `G_j - G_{i+1}`,
  S2 `G_k - G_{j+1}`, the block `G_k - G_{i+1}`) and no move is excluded as an identity, because
  reversing a whole cycle changes its cost. Cyclic tours only.

  Open paths use the virtual edge between `tour[n - 1]` and `tour[0]` (cost 0, `analysis-3opt.md`
  section 8.3): at `k = n - 1` every distance to `f` is 0, and `"open_free_start"` adds the anchor
  `i = -1` whose `a` is virtual, so every distance to `a` and `d_ab` are 0.
  """
  n = len(tour)
  is_open = topology in ("open_fixed_start", "open_free_start")
  b = int(tour[i + 1])
  if i < 0:  # the virtual city sits before `tour[0]`: it is at distance 0 from every city
    row_a = np.zeros(dist.shape[1], dtype=dist.dtype)
  else:
    row_a = dist[int(tour[i])]
  d_ab = int(row_a[b])
  best_delta = 0
  best: ThreeOptMove | None = None
  for j in range(i + 1, k_max):
    c, d = int(tour[j]), int(tour[j + 1])
    d_cd = int(dist[c, d])
    if j > i + 1:
      delta = int(row_a[c]) + int(dist[b, d]) - d_ab - d_cd
      if prefix is not None:
        delta += int(prefix[j] - prefix[i + 1])
      if delta < best_delta:
        best_delta, best = delta, (delta, i, j, j, 1)

    ks = np.arange(j + 1, k_max + 1)
    e, f = tour[ks], tour[(ks + 1) % n]
    d_ef = dist[e, f]
    d_be, d_bf, d_cf, d_df = dist[b, e], dist[b, f], dist[c, f], dist[d, f]
    if is_open:  # k = n - 1 is the last entry: `f` is the virtual city
      d_ef[-1] = d_bf[-1] = d_cf[-1] = d_df[-1] = 0
    old3 = d_ab + d_cd + d_ef
    # Arcs of cases 5, 6, 7 that the symmetric scan reads backwards: `e -> b`, `e -> c`, `d -> b`.
    if prefix is None:
      d_eb, d_ec, d_db = d_be, dist[c, e], int(dist[b, d])
    else:
      d_eb, d_ec, d_db = dist[e, b], dist[e, c], int(dist[d, b])
    deltas = np.full((len(ks), 6), _INVALID_DELTA, dtype=np.int64)
    if not skip_redundant_two_opt_cases:
      deltas[1:, 0] = (dist[c, e] + d_df - d_cd - d_ef)[1:]  # case 2 needs |S2| >= 2
      deltas[:, 1] = row_a[e] + d_bf - d_ab - d_ef  # case 3
      if prefix is None and ((topology == "cycle" and i == 0) or (topology == "open_free_start" and i == -1)):
        deltas[ks == n - 1, 1] = _INVALID_DELTA  # reversing everything but `a` keeps the cycle
    deltas[:, 2] = int(row_a[c]) + d_be + d_df - old3
    deltas[:, 3] = int(row_a[d]) + d_eb + d_cf - old3
    deltas[:, 4] = int(row_a[d]) + d_ec + d_bf - old3
    deltas[:, 5] = row_a[e] + d_db + d_cf - old3
    if prefix is not None:
      flip_s1 = int(prefix[j] - prefix[i + 1])
      flip_s2 = prefix[ks] - prefix[j + 1]
      if not skip_redundant_two_opt_cases:
        deltas[1:, 0] += flip_s2[1:]
        deltas[:, 1] += prefix[ks] - prefix[i + 1]
      deltas[:, 2] += flip_s1 + flip_s2
      deltas[:, 4] += flip_s1
      deltas[:, 5] += flip_s2
    flat = int(np.argmin(deltas))
    delta = int(deltas.flat[flat])
    if delta < best_delta:
      best_delta, best = delta, (delta, i, j, int(ks[flat // 6]), flat % 6 + 2)
  return best


def anchor_best_candidates(
  tour: np.ndarray,
  dist: np.ndarray,
  candidates: np.ndarray,
  positions: np.ndarray,
  i: int,
  inner_k: int,
) -> ThreeOptMove | None:
  """Return the steepest improving candidate-list move anchored at removed edge `(i, i + 1)`.

  Mirrors `three_opt_scan_candidates_at` in `three_opt_common.cuh`: 2-opt moves adding
  `(a, v1)` for `v1` in `N_k(a)`, and pure 3-opt moves adding `(a, v1)` and `(b, v2)` from
  both lists under the gain criterion `d(a, v1) < d(a, b)` or `d(b, v2) < d(a, b)`.
  The device prunes with an exact lower bound; here every proposal is priced by
  `three_opt_delta`, which reaches the same minimum.

  `positions[v] < 0` marks a node that is not part of `tour` (another route, or the depot of an
  intra-route scan, `LocalSearchCPURouteThreeOpt`); such neighbours are skipped. A full tour
  has no negative entry, so the tour classes are unaffected.
  """
  n = len(tour)
  a, b = int(tour[i]), int(tour[(i + 1) % n])
  d_ab = int(dist[a, b])
  cand_a, cand_b = candidates[a], candidates[b]
  best_delta = 0
  best: ThreeOptMove | None = None

  def offer(i0: int, j0: int, k0: int, case_id: int) -> None:
    nonlocal best_delta, best
    delta = three_opt_delta(tour, dist, i0, j0, k0, case_id)
    if delta < best_delta:
      best_delta, best = delta, (delta, i0, j0, k0, case_id)

  for v1 in cand_a:
    p1 = int(positions[v1])
    if p1 > i + 1 and not (i == 0 and p1 == n - 1):
      offer(i, p1, p1, 1)

  for v1 in cand_a:
    if int(dist[a, v1]) >= d_ab:
      break
    p1 = int(positions[v1])
    if p1 < 0:
      continue
    for v2 in cand_b[:inner_k]:
      p2 = int(positions[v2])
      if p2 < 0:
        continue
      for cuts in _cyclic_proposals(i, p1, p2, n):
        offer(*_canonical_cuts(*cuts))

  for v2 in cand_b:
    if int(dist[b, v2]) >= d_ab:
      break
    p2 = int(positions[v2])
    if p2 < 0:
      continue
    for v1 in cand_a[:inner_k]:
      if int(dist[a, v1]) < d_ab:
        continue
      p1 = int(positions[v1])
      if p1 < 0:
        continue
      for cuts in _cyclic_proposals(i, p1, p2, n):
        offer(*_canonical_cuts(*cuts))
  return best


class LocalSearchCPUTourThreeOpt(StrategyBase, LocalSearchStrategy):
  """
  CPU 3-opt local search with a selectable acceptance rule.

  Both modes share one neighbourhood scan; each anchor `i` (first cut) keeps its own
  steepest improving move, mirroring the one-candidate-per-thread layout of the GPU:

  - `"best"`: apply the single steepest move per pass (reference for GPU `batch`/`naive`).
  - `"multi_move"`: apply every mutually disjoint improving anchor move per pass, steepest
    first (Rocki & Suda, 2013; reference for GPU `multi_move`).

  Tie order across anchors is increasing `i`; the GPU twin scans `(i mod B, i)` (strided anchors,
  smallest thread first), so the orders coincide only when the anchor count is at most `B` and
  CPU/GPU parity is by cost, with arrays differing only on a cross-anchor tie.

  Open paths (`return_to_depot=False`) run the virtual-edge scan (`three_opt_topology`): the edge
  `(tour[n - 1], tour[0])` costs 0, `tour[0]` stays in place when it is a fixed start (an open VRP
  route begins at the depot) and may move otherwise (`analysis-3opt.md` section 8.3).

  `candidate_k` restricts the scan to the `k` nearest neighbours of each cut endpoint
  (`DP10-20`) when the topology admits it (`candidate_lists_admissible`: a cyclic tour
  spanning the whole instance); otherwise, including every open path, the exhaustive scan runs.

  `skip_redundant_two_opt_cases` governs every exhaustive scan that runs, including the one
  that replaces the candidate scan when `candidate_lists_admissible` is False. With `True` it
  skips the per-triple reconnection cases 2 and 3, which are 2-opt moves already reached by
  case 1 and by pure 3-opt cases at other triples; the result can then be the mirrored
  array of the same cycle (`analysis-3opt.md` section 5). With candidate lists active the
  flag has no effect, because the candidate scan never evaluates per-triple cases 2 and 3
  (`analysis-3opt.md` section 3.2). `False` keeps the full scan and its tie-breaking.

  The deltas assume `d(u, v) == d(v, u)`, so an `ATSP` context raises `ValueError` (`BUG-140`);
  [three_opt.py::LocalSearchCPUTourThreeOptAsymmetric](./three_opt.py) prices directed arcs.
  """

  #: Directed (`ATSP`) pricing: arcs keep their direction and the flip cost `G` is added.
  _DIRECTED: ClassVar[bool] = False

  def __init__(
    self,
    max_iterations: int = 10,
    mode: ThreeOptCPUMode = "best",
    candidate_k: int | None = None,
    inner_candidate_k: int | None = None,
    skip_redundant_two_opt_cases: bool = False,
  ) -> None:
    """
    Initialize the CPU 3-opt strategy.

    Args:
        max_iterations: Maximum 3-opt passes per route; `0` disables improvement.
        mode: Acceptance rule, one of `"best"`, `"multi_move"`.
        candidate_k: Neighbour-list width `N_k`; `None` or `<= 0` keeps the exhaustive scan.
        inner_candidate_k: Optional cap on the second endpoint's neighbours (`None` uses
            `candidate_k`).
        skip_redundant_two_opt_cases: `True` skips the per-triple cases 2 and 3 in every
            exhaustive scan; no effect while candidate lists are active (see the class docstring).
    """
    super().__init__()
    if mode not in _CPU_MODES:
      raise ValueError(f"Invalid 3-opt CPU mode {mode!r}; expected one of {sorted(_CPU_MODES)}")
    if max_iterations < 0:
      raise ValueError(f"max_iterations must be >= 0, got {max_iterations}")
    if inner_candidate_k is not None and inner_candidate_k < 0:
      raise ValueError(f"inner_candidate_k must be >= 0 or None, got {inner_candidate_k}")
    self.mode: ThreeOptCPUMode = mode
    self.max_iterations: int = max_iterations
    self.candidate_k: int | None = candidate_k
    self.inner_candidate_k: int | None = inner_candidate_k
    self.skip_redundant_two_opt_cases: bool = skip_redundant_two_opt_cases

  def _validate_context(self, context: ProblemContext) -> None:
    """Reject `ATSP`: the symmetric deltas misprice directed arcs (`BUG-140`).

    The declared `problem_type` decides, never the matrix values.
    """
    reject_atsp(context, type(self).__name__)

  def _flip_prefix(self, tour: np.ndarray, distances: np.ndarray) -> np.ndarray | None:
    """Return the directed flip-cost vector `G`, or `None` when the matrix is symmetric by contract."""
    return directed_flip_prefix(tour, distances) if self._DIRECTED else None

  def _candidate_table(self, context: ProblemContext, route_width: int, largest_node: int) -> np.ndarray | None:
    """Return the `N_k` table when candidate pruning is admissible, else `None`."""
    if self.candidate_k is None or self.candidate_k <= 0:
      return None
    if not candidate_lists_admissible(context, route_width):
      return None
    table = context.get_cpu_candidate_list(self.candidate_k)
    return table if largest_node < table.shape[0] else None

  def _anchor_moves(
    self,
    tour: np.ndarray,
    dist: np.ndarray,
    candidates: np.ndarray | None,
    *,
    topology: ThreeOptTopology,
  ) -> list[ThreeOptMove]:
    """Return each anchor's steepest improving move, in ascending anchor order."""
    n = len(tour)
    moves: list[ThreeOptMove | None]
    if candidates is None:
      k_max = n - 2 if topology == "depot_route" else n - 1
      first_anchor = -1 if topology == "open_free_start" else 0
      prefix = self._flip_prefix(tour, dist)
      moves = [
        anchor_best_exhaustive(
          tour,
          dist,
          i,
          k_max,
          topology=topology,
          skip_redundant_two_opt_cases=self.skip_redundant_two_opt_cases,
          prefix=prefix,
        )
        for i in range(first_anchor, k_max - 1)
      ]
    else:
      cand_width = int(candidates.shape[1])
      inner = self.inner_candidate_k
      inner_k = min(cand_width, inner) if inner is not None and inner > 0 else cand_width
      positions = inverse_positions(tour)
      moves = [anchor_best_candidates(tour, dist, candidates, positions, i, inner_k) for i in range(n)]
    return [move for move in moves if move is not None]

  def _step(
    self,
    tour: np.ndarray,
    dist: np.ndarray,
    candidates: np.ndarray | None,
    *,
    topology: ThreeOptTopology,
  ) -> np.ndarray | None:
    """Return `tour` after one pass, or `None` when no improving move exists."""
    moves = self._anchor_moves(tour, dist, candidates, topology=topology)
    if not moves:
      return None
    if self.mode == "best":
      _, i, j, k, case_id = min(moves, key=lambda move: move[0])
      return apply_three_opt_case(tour, i, j, k, case_id)

    # Two moves are independent iff their spans `[i, k]` are disjoint: `tour[0]` is
    # invariant and neither move touches the other's cut endpoints.
    chosen: list[ThreeOptMove] = []
    for move in sorted(moves, key=lambda m: m[0]):
      if all(move[3] < other[1] or other[3] < move[1] for other in chosen):
        chosen.append(move)
    result = tour
    for _, i, j, k, case_id in chosen:
      result = apply_three_opt_case(result, i, j, k, case_id)
    return result

  def _refine(
    self,
    tour: np.ndarray,
    dist: np.ndarray,
    candidates: np.ndarray | None,
    *,
    topology: ThreeOptTopology,
  ) -> np.ndarray:
    """Run up to `max_iterations` passes on a copy of `tour`."""
    improved: np.ndarray = np.asarray(tour, dtype=np.int32).copy()
    if len(improved) < 4:
      return improved
    for _ in range(self.max_iterations):
      stepped = self._step(improved, dist, candidates, topology=topology)
      if stepped is None:
        break
      improved = stepped
    return improved

  def improve(self, route: Route, context: ProblemContext) -> Route:
    """Improve a single 1D route `(n_cities,)` using CPU 3-opt."""
    self._validate_context(context)
    topology = three_opt_topology(context)
    route_np = np.asarray(route, dtype=np.int32)
    dist = context.get_cpu_distances().astype(np.int64, copy=False)
    largest = int(route_np.max()) if route_np.size else -1
    candidates = self._candidate_table(context, int(route_np.shape[-1]), largest)
    return self._refine(route_np, dist, candidates, topology=topology)

  @time_strategy
  def improve_batch(self, routes: RouteOrRoutes, context: ProblemContext) -> RouteOrRoutes:
    """Improve a 1D route `(n_cities,)` or 2D batch `(N, n_cities)` using CPU 3-opt."""
    self._validate_context(context)
    topology = three_opt_topology(context)
    batch_np, was_1d, was_gpu = to_cpu_batch(routes)
    dist = context.get_cpu_distances().astype(np.int64, copy=False)
    largest = int(batch_np.max()) if batch_np.size else -1
    candidates = self._candidate_table(context, int(batch_np.shape[-1]), largest)
    improved: np.ndarray = np.empty_like(batch_np, dtype=np.int32)
    for idx in range(len(batch_np)):
      improved[idx] = self._refine(batch_np[idx], dist, candidates, topology=topology)
    return restore_routes_shape(improved, was_1d, to_gpu=was_gpu)


class LocalSearchCPUTourThreeOptAsymmetric(LocalSearchCPUTourThreeOpt):
  """
  CPU 3-opt with directed deltas for `ATSP` (`DP18-9`, `BUG-140`); also accepts `TSP`.

  Same seven reconnections and acceptance rules as
  [three_opt.py::LocalSearchCPUTourThreeOpt](./three_opt.py), priced on directed arcs. With
  S1 = `tour[i + 1 .. j]` and S2 = `tour[j + 1 .. k]`, the net orientation left by
  `apply_three_opt_case` decides which segments flip and so which arcs are read:

  - case 1: new arcs `a->c`, `b->d`; S1 flips.
  - case 2: `c->e`, `d->f`; S2 flips.
  - case 3: `a->e`, `b->f`; the whole block `tour[i + 1 .. k]` flips.
  - case 4: `a->c`, `b->e`, `d->f`; S1 and S2 flip.
  - case 5: `a->d`, `e->b`, `c->f`; nothing flips.
  - case 6: `a->d`, `e->c`, `b->f`; S1 flips.
  - case 7: `a->e`, `d->b`, `c->f`; S2 flips.

  A flip of `tour[x..y]` costs `G_y - G_x` with the prefix vector of
  [directed_helpers.py::directed_flip_prefix](./directed_helpers.py), rebuilt each pass in `O(n)`. On a symmetric
  matrix `G` is zero and the class prices every move like the symmetric class.

  Scope:

  - Only full cyclic tours are accepted; an open path or a depot-bounded route raises
    `ValueError`.
  - Case 3 at `(i, k) = (0, n - 1)` is scanned: it reads the same cycle backwards, which is an
    identity only on a symmetric matrix, so the exclusion applies to the symmetric class alone.
  - `candidate_k` is accepted but ignored: the scan is always exhaustive, as for an open path.
    Directed pruning would need an outgoing and an incoming candidate list per node, a separate
    measured task, and `candidate_lists_admissible` is shared with the mutations.
  - `skip_redundant_two_opt_cases` keeps its meaning; the reachable arrays and the best directed
    delta are the same with and without it (checked by enumeration), only tie order differs.
  - `G` and the deltas use 64-bit integers here; the GPU twin is `int32`, see its docstring.
  """

  _DIRECTED: ClassVar[bool] = True

  @override
  def _validate_context(self, context: ProblemContext) -> None:
    """Accept `TSP` and `ATSP` full cyclic tours only."""
    require_full_cyclic_tour(context, type(self).__name__)

  @override
  def _candidate_table(self, context: ProblemContext, route_width: int, largest_node: int) -> np.ndarray | None:
    """Always the exhaustive scan: directed candidate lists are not implemented."""
    return None


__all__: list[str] = [
  "LocalSearchCPUTourThreeOpt",
  "LocalSearchCPUTourThreeOptAsymmetric",
  "ThreeOptCPUMode",
  "ThreeOptMove",
  "ThreeOptTopology",
  "anchor_best_candidates",
  "anchor_best_exhaustive",
  "apply_three_opt_case",
  "three_opt_delta",
  "three_opt_topology",
  "tour_cost",
]
