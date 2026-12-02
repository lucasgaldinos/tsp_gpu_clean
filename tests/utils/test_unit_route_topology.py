"""CPU-only unit tests for `utils.route_helpers.resolve_route_topology` and `candidate_lists_admissible`.

Both helpers are the single source of truth that every tour-shaped local search (CPU and
GPU 2-opt, and the 3-opt that follows) reads to decide which positions may move and
whether `candidate_k` pruning is sound. Each case below is pinned against the closed-form
topology of the route family it models, using real `Problem`/`ProblemContext` objects
instead of mocks, so a misclassified family fails an exact tuple comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from data_models.problem import Problem
from protocols import ProblemContext
from utils.route_helpers import candidate_lists_admissible, resolve_route_topology

if TYPE_CHECKING:
  from _pytest.mark.structures import ParameterSet

DIMENSION: int = 20
"""Instance size; large enough that the sparse sub-route `[0, 5, 18, 0]` has `max >= len`."""


@dataclass(frozen=True)
class TopologyCase:
  """One route family with its expected topology flags and candidate admissibility."""

  problem_type: str
  return_to_depot: bool | None
  route_width: int
  expected_topology: tuple[bool, bool, bool]
  expected_candidates: bool


def _line_problem(problem_type: str, return_to_depot: bool | None) -> Problem:
  """Build an `EXPLICIT` line-metric problem of `DIMENSION` nodes (`0` is the depot for VRP)."""
  axis = np.arange(DIMENSION, dtype=np.int64)
  distances = np.abs(axis[:, None] - axis[None, :])
  if problem_type == "TSP":
    tsp = Problem(
      name="topology_tsp",
      dimension=DIMENSION,
      problem_type="TSP",
      edge_type="EXPLICIT",
      coordinates=None,
      distances=distances,
    )
    return tsp if return_to_depot is None else tsp.with_constraints(return_to_depot=return_to_depot)
  demands = np.ones(DIMENSION, dtype=np.int64)
  demands[0] = 0
  return Problem(
    name=f"topology_{problem_type.lower()}",
    dimension=DIMENSION,
    problem_type=problem_type,
    edge_type="EXPLICIT",
    coordinates=None,
    distances=distances,
    capacity=DIMENSION,
    demands=demands,
  )


TOPOLOGY_CASES: list[ParameterSet] = [
  pytest.param(
    TopologyCase("TSP", None, DIMENSION, (False, True, True), True),
    id="cyclic-tsp-full-width",
  ),
  pytest.param(
    TopologyCase("TSP", None, 4, (False, True, True), False),
    id="cyclic-tsp-width-differs-from-dimension",
  ),
  pytest.param(
    TopologyCase("TSP", False, DIMENSION, (False, False, False), False),
    id="open-tsp-free-head",
  ),
  pytest.param(
    TopologyCase("CVRP", None, DIMENSION, (True, False, True), False),
    id="depot-bounded-route-0-to-0-full-width",
  ),
  pytest.param(
    TopologyCase("CVRP", None, 4, (True, False, True), False),
    id="sparse-subroute-0-5-18-0",
  ),
  pytest.param(
    TopologyCase("OVRP", None, DIMENSION, (False, False, True), False),
    id="ovrp-open-depot-anchored",
  ),
]


@pytest.mark.parametrize("case", TOPOLOGY_CASES)
def test_resolve_route_topology_classifies_each_route_family(case: TopologyCase) -> None:
  """WHAT: `(has_depot_endpoints, is_cyclic, fixed_start)` for TSP, open TSP, CVRP and OVRP contexts.

  WHY: the three flags drive which `(i, j)` reversals the 2-opt scan enumerates; a depot-bounded
  route read as cyclic would move its depot endpoints, and an OVRP route read as an open
  TSP path would reverse a prefix containing the depot.
  EXPECTED: the exact tuple pinned for each family.
  """
  context = ProblemContext(_line_problem(case.problem_type, case.return_to_depot), xp=np, seed=0)

  assert resolve_route_topology(context) == case.expected_topology


@pytest.mark.parametrize("case", TOPOLOGY_CASES)
def test_candidate_lists_admissible_only_for_full_width_cycles(case: TopologyCase) -> None:
  """WHAT: candidate-list admissibility across the same route families and widths.

  WHY: candidate mode inverts the tour through a dense `0..n-1` permutation, which only
  exists for a Hamiltonian cycle spanning the whole instance; a sub-route such as
  `[0, 5, 18, 0]` (`max >= len`) must keep the exhaustive scan (`BUG-107`).
  EXPECTED: `True` only for the cyclic TSP whose width equals `context.dimension`.
  """
  context = ProblemContext(_line_problem(case.problem_type, case.return_to_depot), xp=np, seed=0)

  assert candidate_lists_admissible(context, case.route_width) is case.expected_candidates


def test_sparse_subroute_width_matches_closed_topology() -> None:
  """WHAT: the sparse sub-route `[0, 5, 18, 0]` is classified as depot-bounded with width `4`.

  WHY: its largest node id (`18`) exceeds its length (`4`), the shape that broke inverse
  position tables before (`BUG-19`); the helper must reject it from metadata alone.
  EXPECTED: depot-bounded topology and no candidate pruning, with the route values never read.
  """
  route = np.array([0, 5, 18, 0], dtype=np.int32)
  context = ProblemContext(_line_problem("CVRP", None), xp=np, seed=0)

  assert int(route.max()) >= len(route)
  assert resolve_route_topology(context) == (True, False, True)
  assert candidate_lists_admissible(context, len(route)) is False
