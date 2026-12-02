"""Shared builders and oracles for the intra-route 3-opt tests (`Task 18.5`, `Task 18.6`).

`make_route_instance` builds an `EUC_2D` VRP problem plus a batch of `0`-delimited rows, and
`route_cost` / `best_neighbour_cost` are the oracles: they recompute a route's cost and enumerate
every 3-opt reconnection from the plain definition (slices of the node sequence), sharing no code
with `three_opt_delta` or `apply_three_opt_case`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from data_models.problem import Problem
from data_models.vrp_constraints import VRPConstraints

if TYPE_CHECKING:
  from collections.abc import Callable


@dataclass(frozen=True)
class RouteInstance:
  """A VRP problem and a batch of `0`-delimited rows `(rows, width)` over its customers."""

  problem: Problem
  batch: np.ndarray

  @property
  def closed(self) -> bool:
    """Whether vehicles return to the depot."""
    return bool(self.problem.constraints.return_to_depot)


def _random_delimited_batch(rng: np.random.Generator, n_cust: int, rows: int, max_routes: int) -> np.ndarray:
  """Return `rows` delimited rows `[0, r1, 0, r2, 0, ..., 0]` padded with zeros to a common width."""
  width = n_cust + max_routes + 1
  batch = np.zeros((rows, width), dtype=np.int32)
  for row_idx in range(rows):
    customers = rng.permutation(np.arange(1, n_cust + 1, dtype=np.int32))
    cuts = np.sort(rng.choice(np.arange(1, n_cust), size=max_routes - 1, replace=False))
    pos = 1
    for route in np.split(customers, cuts):
      batch[row_idx, pos : pos + route.size] = route
      pos += route.size + 1
  return batch


def _make_route_instance(
  *,
  problem_type: str = "CVRP",
  dimension: int = 15,
  rows: int = 4,
  max_routes: int = 3,
  seed: int = 0,
  max_route_distance: float | None = None,
) -> RouteInstance:
  """Build a random `EUC_2D` instance; `OVRP` drops the return edge, `DCVRP` needs `max_route_distance`."""
  rng = np.random.default_rng(seed)
  coords = rng.uniform(0.0, 100.0, size=(dimension, 2))
  coords[0] = [50.0, 50.0]
  demands = np.ones(dimension, dtype=np.int64)
  demands[0] = 0
  constraints = VRPConstraints(
    capacity=dimension,
    max_route_distance=max_route_distance,
    return_to_depot=problem_type != "OVRP",
  )
  problem = Problem(
    name=f"route_three_opt_{problem_type.lower()}_{seed}",
    dimension=dimension,
    problem_type=problem_type,
    edge_type="EUC_2D",
    coordinates=coords,
    distances=None,
    capacity=dimension,
    demands=demands,
    constraints=constraints,
  )
  return RouteInstance(problem, _random_delimited_batch(rng, dimension - 1, rows, max_routes))


@pytest.fixture
def make_route_instance() -> Callable[..., RouteInstance]:
  """Factory fixture for `RouteInstance` (random routes, deterministic per `seed`)."""
  return _make_route_instance


def _route_cost(route: list[int], dist: np.ndarray, *, closed: bool) -> int:
  """Cost of the path `0 -> route -> (0 when closed)`, recomputed edge by edge."""
  stops = [0, *route, 0] if closed else [0, *route]
  return sum(int(dist[a, b]) for a, b in itertools.pairwise(stops))


@pytest.fixture
def route_cost() -> Callable[..., int]:
  """Oracle: `route_cost(route, dist, closed=...)` of one customer sequence."""
  return _route_cost


def _best_neighbour_cost(route: list[int], dist: np.ndarray, *, closed: bool) -> int:
  """Cheapest cost over the route and every single 3-opt reconnection of it (the steepest move's result).

  Cuts `i < j < k` remove three edges of the sequence `[0, *route, (0)]`; the seven reconnections
  are written out from the segment definition (`head S1 S2 tail`, primes mark reversal):
  `S1' S2`, `S1 S2'`, `S2' S1'`, `S1' S2'`, `S2 S1`, `S2 S1'`, `S2' S1`. An open route may also cut
  the edge to its virtual end, which leaves an empty tail. The depot at index 0 (and the closing
  depot) are never inside a segment.
  """
  seq = [0, *route, 0] if closed else [0, *route]
  n = len(seq)
  k_max = n - 2 if closed else n - 1
  best = _route_cost(route, dist, closed=closed)

  def cost(candidate: list[int]) -> int:
    return sum(int(dist[a, b]) for a, b in itertools.pairwise(candidate))

  for i in range(0, k_max):
    for j in range(i + 1, k_max + 1):
      head, s1, rest = seq[: i + 1], seq[i + 1 : j + 1], seq[j + 1 :]
      best = min(best, cost(head + s1[::-1] + rest))  # pure 2-opt, case 1
      for k in range(j + 1, k_max + 1):
        s2, tail = seq[j + 1 : k + 1], seq[k + 1 :]
        for mid in (
          s1 + s2[::-1],
          s2[::-1] + s1[::-1],
          s1[::-1] + s2[::-1],
          s2 + s1,
          s2 + s1[::-1],
          s2[::-1] + s1,
        ):
          best = min(best, cost(head + mid + tail))
  return best


@pytest.fixture
def best_neighbour_cost() -> Callable[..., int]:
  """Oracle: `best_neighbour_cost(route, dist, closed=...)`, the cost after one steepest 3-opt move."""
  return _best_neighbour_cost
