"""
Constraint overrides survive the problem catalogue builders (`BUG-143`, `DP17-10`, Task 18.11).

`problem_catalog.py::_finalize_problem_config` rebuilt the `ProblemConfig` from `(name, optimal, size,
problem_type)` only, so an existing entry with `return_to_depot: false` or `capacity: N` lost its
override whenever the `--tsp-files` / `--problems` modes re-resolved it, and the run silently became a
closed one carrying the canonical (cycle) optimum.

The matched entry's overrides must be carried over and, as in `load_problem_and_optimal`, an entry with
overrides never receives the auto-resolved canonical optimum: only its own explicit `optimal` is kept.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from benchmarking.runner.config_models import ProblemConfig
from benchmarking.runner.orchestration_helpers import load_problem_and_optimal, resolve_problem_selection
from benchmarking.runner.problem_catalog import build_problem_configs_from_duckdb, build_problem_configs_from_tsp_files
from loaders.tsplib_ingestor import ingest_tsplib_directory_to_duckdb

if TYPE_CHECKING:
  from pathlib import Path

_TSP_NAME: str = "open_tsp4"
_CVRP_NAME: str = "cap_cvrp4"
_TSP_CYCLE_OPTIMUM: float = 95.0
_CVRP_CAPACITY: int = 20
_TSP_MATRIX: str = "0 10 15 20\n10 0 35 25\n15 35 0 30\n20 25 30 0"
_TOUR_BODY: str = "NAME : {name}.opt.tour\nTYPE : TOUR\nDIMENSION : 4\nTOUR_SECTION\n1\n2\n3\n4\n-1\nEOF\n"
_CVRP_BODY: str = (
  f"NAME : {_CVRP_NAME}\nTYPE : CVRP\nDIMENSION : 4\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 10\n"
  "NODE_COORD_SECTION\n1 0 0\n2 10 0\n3 10 10\n4 0 10\n"
  "DEMAND_SECTION\n1 0\n2 3\n3 3\n4 3\nDEPOT_SECTION\n1\n-1\nEOF\n"
)


@pytest.fixture
def catalog_dir(tmp_path: Path) -> Path:
  """Directory with a TSP instance (cycle optimum resolvable from its `.opt.tour`) and a CVRP instance."""
  target = tmp_path / "catalog"
  target.mkdir()
  (target / f"{_TSP_NAME}.tsp").write_text(
    f"NAME : {_TSP_NAME}\nTYPE : TSP\nDIMENSION : 4\nEDGE_WEIGHT_TYPE : EXPLICIT\n"
    f"EDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n{_TSP_MATRIX}\nEOF\n"
  )
  (target / f"{_TSP_NAME}.opt.tour").write_text(_TOUR_BODY.format(name=_TSP_NAME))
  (target / f"{_CVRP_NAME}.vrp").write_text(_CVRP_BODY)
  return target


@pytest.fixture
def catalog_db(tmp_path: Path, catalog_dir: Path) -> Path:
  """DuckDB populated from `catalog_dir`."""
  db_path = tmp_path / "catalog.duckdb"
  assert ingest_tsplib_directory_to_duckdb(catalog_dir, db_path) == 2
  return db_path


def _existing_entries() -> list[ProblemConfig]:
  """Catalogue entries as `problems.json` declares them: overrides set, `optimal` unset."""
  return [
    ProblemConfig(name=_TSP_NAME, optimal=None, size=4, return_to_depot=False),
    ProblemConfig(name=_CVRP_NAME, optimal=None, size=4, capacity=_CVRP_CAPACITY),
  ]


def _assert_overrides_survive(configs: list[ProblemConfig]) -> None:
  by_name = {cfg.name: cfg for cfg in configs}
  assert by_name[_TSP_NAME].return_to_depot is False
  assert by_name[_TSP_NAME].optimal is None
  assert by_name[_CVRP_NAME].capacity == _CVRP_CAPACITY
  assert by_name[_CVRP_NAME].optimal is None


class TestCatalogBuildersKeepOverrides:
  """Builders carry the matched entry's overrides and withhold the canonical optimum."""

  def test_tsp_files_builder(self, catalog_dir: Path) -> None:
    configs, _ = build_problem_configs_from_tsp_files(
      [catalog_dir / f"{_TSP_NAME}.tsp", catalog_dir / f"{_CVRP_NAME}.vrp"],
      existing_configs=_existing_entries(),
      tsp_dir=catalog_dir,
    )
    _assert_overrides_survive(configs)

  def test_duckdb_builder(self, catalog_db: Path) -> None:
    configs = build_problem_configs_from_duckdb(
      catalog_db, problem_names=[_TSP_NAME, _CVRP_NAME], existing_configs=_existing_entries()
    )
    _assert_overrides_survive(configs)

  def test_explicit_optimal_is_kept_with_overrides(self, catalog_dir: Path) -> None:
    existing = [ProblemConfig(name=_TSP_NAME, optimal=123.0, size=4, return_to_depot=False)]
    configs, _ = build_problem_configs_from_tsp_files(
      [catalog_dir / f"{_TSP_NAME}.tsp"], existing_configs=existing, tsp_dir=catalog_dir
    )
    assert configs[0].optimal == pytest.approx(123.0)
    assert configs[0].return_to_depot is False

  def test_control_without_overrides_gets_canonical_optimum_from_db(self, catalog_db: Path) -> None:
    """Control: an entry without overrides still receives the DB's canonical optimum, so `None` above is meaningful."""
    existing = [ProblemConfig(name=_TSP_NAME, optimal=None, size=4)]
    configs = build_problem_configs_from_duckdb(catalog_db, problem_names=[_TSP_NAME], existing_configs=existing)
    assert configs[0].optimal == pytest.approx(_TSP_CYCLE_OPTIMUM)
    assert not configs[0].has_constraint_overrides()


class TestSelectionToLoadEndToEnd:
  """`resolve_problem_selection` then `load_problem_and_optimal`: the open path stays open and optimum-free."""

  def test_tsp_files_mode(self, catalog_dir: Path) -> None:
    configs, path_map = resolve_problem_selection(
      problem_configs=None,
      tsp_files=[catalog_dir / f"{_TSP_NAME}.tsp", catalog_dir / f"{_CVRP_NAME}.vrp"],
      problem_names=None,
      default_problems=_existing_entries(),
      resolved_tsp_dir=catalog_dir,
      resolved_db_path=None,
      has_tsp_dir=True,
      has_db=False,
    )
    self._assert_loaded(configs, path_map, catalog_dir, db_path=None)

  def test_problems_mode_tsp_dir(self, catalog_dir: Path) -> None:
    configs, path_map = resolve_problem_selection(
      problem_configs=None,
      tsp_files=None,
      problem_names=[_TSP_NAME, _CVRP_NAME],
      default_problems=_existing_entries(),
      resolved_tsp_dir=catalog_dir,
      resolved_db_path=None,
      has_tsp_dir=True,
      has_db=False,
    )
    self._assert_loaded(configs, path_map, catalog_dir, db_path=None)

  def test_problems_mode_db(self, catalog_dir: Path, catalog_db: Path) -> None:
    configs, path_map = resolve_problem_selection(
      problem_configs=None,
      tsp_files=None,
      problem_names=[_TSP_NAME, _CVRP_NAME],
      default_problems=_existing_entries(),
      resolved_tsp_dir=catalog_dir,
      resolved_db_path=catalog_db,
      has_tsp_dir=True,
      has_db=True,
    )
    self._assert_loaded(configs, path_map, catalog_dir, db_path=catalog_db)

  @staticmethod
  def _assert_loaded(
    configs: list[ProblemConfig], path_map: dict[str, Path], tsp_dir: Path, *, db_path: Path | None
  ) -> None:
    by_name = {cfg.name: cfg for cfg in configs}
    problem, optimal = load_problem_and_optimal(
      by_name[_TSP_NAME],
      tsp_path_map=path_map,
      has_db=db_path is not None,
      resolved_db_path=db_path,
      has_tsp_dir=True,
      resolved_tsp_dir=tsp_dir,
    )
    assert problem.constraints.return_to_depot is False
    assert optimal is None
    cvrp, cvrp_optimal = load_problem_and_optimal(
      by_name[_CVRP_NAME],
      tsp_path_map=path_map,
      has_db=db_path is not None,
      resolved_db_path=db_path,
      has_tsp_dir=True,
      resolved_tsp_dir=tsp_dir,
    )
    assert cvrp.constraints.capacity == _CVRP_CAPACITY
    assert cvrp_optimal is None
