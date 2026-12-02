"""`HCP` support through the 0/1 symmetric-TSP reduction (`DP18-10`, Task 18.14).

A graph `G = (V, E)` becomes a symmetric cost matrix with `c(u, v) = 0` for `{u, v}` in `E` and
`c(u, v) = 1` otherwise (Karp, 1972; Garey & Johnson, 1979). A tour then costs the number of
non-graph edges it uses, so cost 0 is exactly a Hamiltonian cycle. The graph edges come from the
`hcp_problems` table of `datasets/db/routing.duckdb` (read only).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import jsonschema  # type: ignore[import-untyped]  # no stubs installed; same as test_unit_config_validation.py
import numpy as np
import pytest

from algorithms.strategies.local_search import LocalSearchCPUTourTwoOpt
from benchmarking.runner.config_models import ProblemConfig
from data_models.exceptions import InvalidProblemDataError
from data_models.problem import VALID_PROBLEM_TYPES, Problem
from loaders.database_loader import DatabaseLoader
from loaders.problem_type_handlers import PROBLEM_TYPE_HANDLERS, HcpHandler, build_hcp_cost_matrix
from protocols.problem_context import ProblemContext

if TYPE_CHECKING:
  from collections.abc import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTING_DB = REPO_ROOT / "datasets" / "db" / "routing.duckdb"
PROBLEMS_SCHEMA = REPO_ROOT / "configs" / "schemas" / "problems.schema.json"

# Hamiltonian ring 0-1-...-7-0 plus two chords.
HAMILTONIAN_EDGES: list[tuple[int, int]] = [(i, (i + 1) % 8) for i in range(8)] + [(0, 4), (2, 6)]
# Same ring minus the edges around vertex 7, except one: vertex 7 has degree 1, so no Hamiltonian cycle exists.
PENDANT_EDGES: list[tuple[int, int]] = [(i, i + 1) for i in range(6)] + [(0, 6), (6, 7), (0, 3), (2, 5)]


def _hcp_problem(name: str, dimension: int, edges: Sequence[tuple[int, int]]) -> Problem:
  """Build an `HCP` problem through the reduction helper."""
  matrix = build_hcp_cost_matrix(name, dimension, [list(e) for e in edges])
  return Problem(
    name=name, dimension=dimension, problem_type="HCP", edge_type="EXPLICIT", coordinates=None, distances=matrix
  )


def _tour_cost(tour: Sequence[int], matrix: np.ndarray) -> int:
  """Cyclic tour cost recomputed with plain Python."""
  n = len(tour)
  return sum(int(matrix[tour[k], tour[(k + 1) % n]]) for k in range(n))


def test_problem_accepts_hcp() -> None:
  """WHAT: `Problem(problem_type="HCP")` is accepted. WHY: the guide cites HCP but `ValueError` rejected it."""
  matrix = np.ones((4, 4), dtype=np.int32) - np.eye(4, dtype=np.int32)
  problem = Problem(
    name="k4", dimension=4, problem_type="HCP", edge_type="EXPLICIT", coordinates=None, distances=matrix
  )
  assert "HCP" in VALID_PROBLEM_TYPES
  assert problem.is_symmetric
  assert not problem.is_vrp


def test_cost_matrix_is_zero_on_graph_edges_one_elsewhere() -> None:
  """WHAT: `build_hcp_cost_matrix` yields the symmetric 0/1 matrix. EXPECTED: 0 on edges and diagonal, 1 elsewhere."""
  matrix = build_hcp_cost_matrix("g", 4, [[0, 1], [1, 2], [2, 3]])
  expected = np.array([[0, 0, 1, 1], [0, 0, 0, 1], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=np.int32)
  assert matrix.dtype == np.int32
  assert np.array_equal(matrix, expected)


def test_cost_matrix_accepts_either_orientation_and_duplicates() -> None:
  """WHAT: an edge listed as (u, v), (v, u) or twice means the same undirected edge."""
  once = build_hcp_cost_matrix("g", 3, [[0, 1]])
  assert np.array_equal(once, build_hcp_cost_matrix("g", 3, [[1, 0], [0, 1], [0, 1]]))


@pytest.mark.parametrize("edges", [[[0, 5]], [[-1, 1]], [[1, 1]]])
def test_cost_matrix_rejects_out_of_range_and_self_loop(edges: list[list[int]]) -> None:
  """WHAT: endpoints outside `[0, n)` and self-loops are invalid graph data, never silently dropped."""
  with pytest.raises(InvalidProblemDataError):
    build_hcp_cost_matrix("g", 3, edges)


def test_hcp_handler_is_registered() -> None:
  """WHAT: the registry dispatches `HCP` to `HcpHandler`, like `ATSP` to `AtspHandler`."""
  assert isinstance(PROBLEM_TYPE_HANDLERS["HCP"], HcpHandler)


@pytest.fixture
def hcp_db(tmp_path: Path) -> Path:
  """DuckDB file shaped like `routing.duckdb` with one `HCP` row (a 4-cycle plus the chord {0, 2})."""
  path = tmp_path / "hcp.duckdb"
  conn = duckdb.connect(str(path))
  conn.execute(
    """
    CREATE TABLE problems (
      id INTEGER PRIMARY KEY, name VARCHAR UNIQUE NOT NULL, type VARCHAR NOT NULL,
      has_solution BOOLEAN NOT NULL DEFAULT false
    );
    CREATE TABLE hcp_problems (
      problem_id INTEGER PRIMARY KEY, dimension INTEGER NOT NULL, adjacency INTEGER[][] NOT NULL,
      comment VARCHAR, tsplib_name VARCHAR
    );
    CREATE TABLE file_tracking (
      id INTEGER PRIMARY KEY, file_path VARCHAR UNIQUE NOT NULL, problem_id INTEGER, checksum VARCHAR,
      last_processed TIMESTAMP DEFAULT CURRENT_TIMESTAMP, file_size BIGINT
    );
    INSERT INTO problems (id, name, type, has_solution) VALUES (1, 'tiny_hcp', 'HCP', false);
    INSERT INTO hcp_problems VALUES (1, 4, [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]], 'tiny', 'tiny_hcp');
    """
  )
  conn.close()
  return path


def test_database_loader_builds_the_zero_one_matrix(hcp_db: Path) -> None:
  """WHAT: `DatabaseLoader.load` on an `HCP` row returns an explicit symmetric 0/1 problem."""
  with DatabaseLoader(hcp_db) as loader:
    assert [row["name"] for row in loader.list_problems("HCP")] == ["tiny_hcp"]
    problem = loader.load("tiny_hcp")
  assert problem.problem_type == "HCP"
  assert problem.edge_type == "EXPLICIT"
  assert problem.distances is not None
  expected = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=np.int32)
  assert np.array_equal(problem.distances, expected)


@pytest.mark.skipif(not ROUTING_DB.is_file(), reason="datasets/db/routing.duckdb not present")
def test_real_routing_database_serves_hcp_instances() -> None:
  """WHAT: the stored `hcp_problems.adjacency` (0-based, one row per undirected edge) loads as `alb1000`."""
  with DatabaseLoader(ROUTING_DB) as loader:
    names = {row["name"] for row in loader.list_problems("HCP")}
    assert "alb1000" in names
    problem = loader.load("alb1000")
  assert problem.problem_type == "HCP"
  assert problem.dimension == 1000
  assert problem.distances is not None
  edges = int((np.triu(problem.distances == 0, k=1)).sum())
  assert edges == 1998
  assert np.array_equal(problem.distances, problem.distances.T)


def test_two_opt_reaches_cost_zero_on_a_known_hamiltonian_graph() -> None:
  """WHAT: the symmetric 2-opt class runs unchanged on the 0/1 matrix and closes a Hamiltonian cycle.

  EXPECTED: from a tour one reversal away from the ring, the result costs 0 and every edge it uses is in `E`.
  """
  problem = _hcp_problem("ring8", 8, HAMILTONIAN_EDGES)
  assert problem.distances is not None
  start = np.array([0, 1, 2, 6, 5, 4, 3, 7], dtype=np.int32)
  assert _tour_cost(start.tolist(), problem.distances) == 1

  context = ProblemContext(problem, xp=np, seed=0)
  improved = LocalSearchCPUTourTwoOpt(max_iterations=50).improve(start, context)

  edge_set = {frozenset(e) for e in HAMILTONIAN_EDGES}
  tour = improved.tolist()
  assert sorted(tour) == list(range(8))
  assert _tour_cost(tour, problem.distances) == 0
  assert all(frozenset((tour[k], tour[(k + 1) % 8])) in edge_set for k in range(8))


def test_graph_with_a_degree_one_vertex_has_no_zero_cost_tour() -> None:
  """WHAT: with a pendant vertex every tour pays at least one non-edge, so cost 0 never appears."""
  problem = _hcp_problem("pendant8", 8, PENDANT_EDGES)
  assert problem.distances is not None
  best = min(_tour_cost([0, *perm], problem.distances) for perm in itertools.permutations(range(1, 8)))
  assert best >= 1


def test_problem_config_and_schema_accept_hcp() -> None:
  """WHAT: `problems.json` entries with `problem_type: "HCP"` pass both the loader model and the JSON schema."""
  assert ProblemConfig(name="alb1000", optimal=None, size=1000, problem_type="hcp").problem_type == "HCP"
  schema = json.loads(PROBLEMS_SCHEMA.read_text(encoding="utf-8"))
  payload = {"problems": [{"name": "alb1000", "size": 1000, "problem_type": "HCP"}]}
  jsonschema.validate(instance=payload, schema=schema)
