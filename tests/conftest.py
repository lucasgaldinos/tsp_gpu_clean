"""Pytest fixtures for hermetic, self-contained testing without external dataset dependencies.

Also owns the collection hook that turns `@pytest.mark.gpu` into an automatic skip
when `protocols.backend.gpu_available()` reports no CUDA device.
"""

import os
import tempfile
from collections.abc import Callable, Generator
from pathlib import Path

import numpy as np
import pytest

if "CUPY_CACHE_DIR" not in os.environ and not os.access(os.path.expanduser("~"), os.W_OK):
  os.environ["CUPY_CACHE_DIR"] = os.path.join(tempfile.gettempdir(), "cupy_cache")

from data_models.problem import Problem
from loaders.database_loader import DatabaseLoader
from loaders.tsplib_loader import TsplibLoader, ingest_tsplib_directory_to_duckdb
from protocols.backend import gpu_available
from protocols.problem_context import ProblemContext

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
TSP_DIR = FIXTURES_DIR / "tsp"
CONFIGS_DIR = FIXTURES_DIR / "configs"

# ---------------------------------------------------------------------------
# GPU availability: delegates to `protocols.backend.gpu_available()`.
# ---------------------------------------------------------------------------


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
  """Skip every `gpu`-marked test when the probe reports no device.

  EXPECTED: without CUDA, the device layer is reported as skipped instead of failing
  inside CuPy; with a device, the marks are inert and the tests run unchanged.
  """
  if gpu_available():
    return
  skip_no_gpu = pytest.mark.skip(reason="CUDA GPU not available")
  for item in items:
    if item.get_closest_marker("gpu") is not None:
      item.add_marker(skip_no_gpu)


@pytest.fixture
def make_population() -> Callable[..., np.ndarray]:
  """Fixture returning a factory for deterministic permutation populations."""

  def _factory(num_routes: int, n_genes: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.arange(n_genes, dtype=np.int32)
    return np.stack([rng.permutation(base) for _ in range(num_routes)]).astype(np.int32, copy=False)

  return _factory


@pytest.fixture
def population(make_population: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
  """Fixture alias for `make_population` supporting legacy and helper calls."""
  return make_population


@pytest.fixture
def directed_tour_cost() -> Callable[[np.ndarray, np.ndarray], int]:
  """Oracle for the directed 2-opt/3-opt deltas (`DP18-9`): the full cyclic tour cost, recomputed.

  Walks every arc `t_k -> t_{k+1}` (wrap-around included) with a plain Python loop over the
  matrix, sharing no code with the `G` prefix vector the production deltas use, so a move's
  delta is checked as `directed_tour_cost(after) - directed_tour_cost(before)`.
  """

  def _cost(tour: np.ndarray, matrix: np.ndarray) -> int:
    n = len(tour)
    return sum(int(matrix[int(tour[k]), int(tour[(k + 1) % n])]) for k in range(n))

  return _cost


@pytest.fixture
def make_asymmetric_matrix() -> Callable[..., np.ndarray]:
  """Factory `(n, seed) -> (n, n)` random asymmetric `int32` matrix with a zero diagonal (`DP18-9`)."""

  def _factory(n: int, seed: int) -> np.ndarray:
    matrix = np.random.default_rng(seed).integers(1, 100, size=(n, n)).astype(np.int32)
    np.fill_diagonal(matrix, 0)
    return matrix

  return _factory


@pytest.fixture
def make_explicit_context() -> Callable[..., ProblemContext]:
  """Factory `(matrix, problem_type="ATSP", seed=0) -> ProblemContext` over an `EXPLICIT` matrix (`DP18-9`)."""

  def _factory(matrix: np.ndarray, problem_type: str = "ATSP", seed: int = 0) -> ProblemContext:
    problem = Problem(
      name=f"explicit_{problem_type.lower()}_{matrix.shape[0]}",
      dimension=int(matrix.shape[0]),
      problem_type=problem_type,
      edge_type="EXPLICIT",
      coordinates=None,
      distances=matrix,
    )
    return ProblemContext(problem, xp=np, seed=seed)

  return _factory


@pytest.fixture(scope="session")
def fixture_tsp_dir() -> Path:
  """Path to the hermetic TSPLIB test files directory."""
  return TSP_DIR


@pytest.fixture(scope="session")
def fixture_config_dir() -> Path:
  """Path to the test configuration directory."""
  return CONFIGS_DIR


@pytest.fixture(scope="session")
def fixture_duckdb_path(tmp_path_factory: pytest.TempPathFactory, fixture_tsp_dir: Path) -> Path:
  """Session-scoped temporary DuckDB database populated from test fixture .tsp files."""
  db_dir = tmp_path_factory.mktemp("db")
  db_path = db_dir / "test_tsp.duckdb"
  ingest_tsplib_directory_to_duckdb(fixture_tsp_dir, db_path)
  return db_path


@pytest.fixture
def burma14_problem(fixture_tsp_dir: Path) -> Generator[Problem, None, None]:
  """Loaded Problem instance for the 14-city GEO instance (burma14)."""
  with TsplibLoader(fixture_tsp_dir) as loader:
    yield loader.load("burma14")


@pytest.fixture
def berlin52_problem(fixture_tsp_dir: Path) -> Generator[Problem, None, None]:
  """Loaded Problem instance for the 52-city EUC_2D instance (berlin52)."""
  with TsplibLoader(fixture_tsp_dir) as loader:
    yield loader.load("berlin52")


@pytest.fixture
def db_loader(fixture_duckdb_path: Path, fixture_tsp_dir: Path) -> Generator[DatabaseLoader, None, None]:
  """DatabaseLoader wired to the session-scoped fixture DuckDB database."""
  with DatabaseLoader(fixture_duckdb_path, fallback_tsp_dir=fixture_tsp_dir) as loader:
    yield loader
