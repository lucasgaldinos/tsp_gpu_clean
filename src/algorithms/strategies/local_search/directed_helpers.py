"""Directed-matrix helpers shared by the 2-opt and 3-opt tour classes (`DP18-9`, `BUG-140`).

The symmetric tour classes refuse an `ATSP` context (`reject_atsp`), the `...Asymmetric`
twins accept only full cyclic tours (`require_full_cyclic_tour`) and price every move with
the flip-cost prefix vector `G` (`directed_flip_prefix`). Keeping these four helpers outside
`two_opt.py` lets `three_opt.py` and `three_opt_gpu.py` import public names from a module that
owns no search code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from utils.route_helpers import resolve_route_topology

if TYPE_CHECKING:
  from protocols.problem_context import ProblemContext


def reject_atsp(context: ProblemContext, class_name: str) -> None:
  """Raise `ValueError` when `context` declares an `ATSP` problem (`BUG-140`, `DP18-9`).

  The symmetric 2-opt/3-opt gains ignore that reversing a segment flips its arcs, which only
  costs nothing when `d(u, v) == d(v, u)`. On an asymmetric matrix they silently accept moves
  that worsen the real cost, so the symmetric classes refuse the declared family instead of
  trusting the matrix. The message names the directed twin, `<class_name>Asymmetric`.
  """
  problem_type: str = str(context.problem.problem_type)
  if problem_type == "ATSP":
    raise ValueError(
      f"{class_name} prices moves with symmetric deltas and cannot refine an ATSP instance; "
      f"use the Asymmetric variant ({class_name}Asymmetric)"
    )


def require_full_cyclic_tour(context: ProblemContext, class_name: str) -> None:
  """Raise `ValueError` unless `context` describes full cyclic tours (the directed scope of `DP18-9`).

  The directed neighbourhood prices the wrap-around arc and the flip vector `G` only for a
  Hamiltonian cycle; an open path or a depot-bounded route has no such arc and is out of scope.
  """
  has_depot_endpoints, is_cyclic, _ = resolve_route_topology(context)
  if has_depot_endpoints or not is_cyclic:
    raise ValueError(
      f"{class_name} accepts only full cyclic tours (return_to_depot=True, no depot endpoints); "
      f"got has_depot_endpoints={has_depot_endpoints}, is_cyclic={is_cyclic}"
    )


def directed_flip_prefix(tour: np.ndarray, distances: np.ndarray) -> np.ndarray:
  """Return the flip-cost prefix vector `G` of `tour`, `(n,)` `int64` (`DP18-9`, `BUG-140`).

  Reversing `tour[x..y]` turns every arc `t_k -> t_{k+1}` inside it into `t_{k+1} -> t_k`.
  On a directed matrix that costs `d(t_{k+1}, t_k) - d(t_k, t_{k+1})` per arc, so with
  `G_0 = 0` and `G_{k+1} = G_k + d(t_{k+1}, t_k) - d(t_k, t_{k+1})` the extra cost of the
  reversal is `G_y - G_x` in `O(1)`. The vector is rebuilt each pass in `O(n)`; the CUDA
  twin is [directed_flip_prefix.cuh::directed_flip_prefix_build](./kernels/directed_flip_prefix.cuh).
  On a symmetric matrix every term is zero and `G` is the zero vector.

  Args:
      tour: Node ids `(n,)`.
      distances: `(dist_stride, dist_stride)` matrix, `distances[u, v]` being the cost of `u -> v`.

  Returns:
      `G` as `int64`, `G[0] == 0`.
  """
  nodes: np.ndarray = np.asarray(tour, dtype=np.intp)
  prefix: np.ndarray = np.zeros(nodes.size, dtype=np.int64)
  if nodes.size > 1:
    tail: np.ndarray = nodes[:-1]
    head: np.ndarray = nodes[1:]
    reverse_minus_forward: np.ndarray = np.asarray(distances[head, tail], dtype=np.int64) - np.asarray(
      distances[tail, head], dtype=np.int64
    )
    np.cumsum(reverse_minus_forward, out=prefix[1:])
  return prefix


def directed_tour_cost(tour: np.ndarray, distances: np.ndarray, *, closed: bool = True) -> int:
  """Return the cost of `tour` walked in its stored direction (`DP18-9`).

  Sums `distances[t_k, t_{k+1}]` and, when `closed`, the wrap-around arc `t_{n-1} -> t_0`.
  Unlike an undirected edge sum it never assumes `d(u, v) == d(v, u)`.
  """
  nodes: np.ndarray = np.asarray(tour, dtype=np.intp)
  if nodes.size < 2:
    return 0
  successors: np.ndarray = np.roll(nodes, -1) if closed else nodes[1:]
  sources: np.ndarray = nodes if closed else nodes[:-1]
  return int(np.asarray(distances[sources, successors], dtype=np.int64).sum())


__all__: list[str] = [
  "directed_flip_prefix",
  "directed_tour_cost",
  "reject_atsp",
  "require_full_cyclic_tour",
]
