"""
Regression tests for the open-path optimum guard in `load_problem_and_optimal` (`DP17-10`, Task 18.11).

A single-vehicle open path is a `TSP`/`ATSP` entry with `return_to_depot=false`. Its cost is not
comparable with a TSPLIB cycle optimum, so the runner must never attach one: any declarative
override (`ProblemConfig.has_constraint_overrides`) leaves `optimal_cost` as `None` on every
loader branch (TSPLIB path map, DuckDB loader, TSPLIB directory loader).

Each case pairs the override entry with a control entry that omits the override and receives the
optimum, so a vacuous `None` (for example a missing `.opt.tour`) cannot make the test pass.
The optimum oracles are the hand-summed cycle costs of the identity tours in `_INSTANCES`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from benchmarking.runner.config_models import ProblemConfig
from benchmarking.runner.orchestration_helpers import load_problem_and_optimal
from loaders.tsplib_ingestor import ingest_tsplib_directory_to_duckdb

if TYPE_CHECKING:
  from collections.abc import Callable
  from pathlib import Path

_DIMENSION: int = 4
_TSP_MATRIX: str = "0 10 15 20\n10 0 35 25\n15 35 0 30\n20 25 30 0"
_ATSP_MATRIX: str = "0 1 5 9\n4 0 2 6\n8 3 0 1\n2 7 4 0"
_TOUR_BODY: str = (
  f"NAME : {{name}}.opt.tour\nTYPE : TOUR\nDIMENSION : {_DIMENSION}\nTOUR_SECTION\n1\n2\n3\n4\n-1\nEOF\n"
)

# problem_type -> (instance name, matrix text, identity-tour cycle cost summed by hand)
_INSTANCES: dict[str, tuple[str, str, float]] = {
  "TSP": ("open_tsp4", _TSP_MATRIX, 10.0 + 35.0 + 30.0 + 20.0),
  "ATSP": ("open_atsp4", _ATSP_MATRIX, 1.0 + 2.0 + 1.0 + 2.0),
}

type LoadFn = Callable[[ProblemConfig, Path, Path], float | None]


@pytest.fixture
def solved_dir(tmp_path: Path) -> Path:
  """Directory with one TSP and one ATSP instance, each next to its `.opt.tour`."""
  target = tmp_path / "solved"
  target.mkdir()
  for problem_type, (name, matrix, _) in _INSTANCES.items():
    (target / f"{name}.tsp").write_text(
      f"NAME : {name}\nTYPE : {problem_type}\nDIMENSION : {_DIMENSION}\n"
      f"EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n"
      f"EDGE_WEIGHT_SECTION\n{matrix}\nEOF\n"
    )
    (target / f"{name}.opt.tour").write_text(_TOUR_BODY.format(name=name))
  return target


@pytest.fixture
def solved_db(tmp_path: Path, solved_dir: Path) -> Path:
  """DuckDB populated from `solved_dir`."""
  db_path = tmp_path / "solved.duckdb"
  assert ingest_tsplib_directory_to_duckdb(solved_dir, db_path) == len(_INSTANCES)
  return db_path


def _load_via_path_map(config: ProblemConfig, tsp_dir: Path, _db: Path) -> float | None:
  path_map = {config.name: tsp_dir / f"{config.name}.tsp"}
  _, optimal = load_problem_and_optimal(
    config, tsp_path_map=path_map, has_db=False, resolved_db_path=None, has_tsp_dir=False, resolved_tsp_dir=None
  )
  return optimal


def _load_via_db(config: ProblemConfig, tsp_dir: Path, db_path: Path) -> float | None:
  _, optimal = load_problem_and_optimal(
    config, tsp_path_map={}, has_db=True, resolved_db_path=db_path, has_tsp_dir=True, resolved_tsp_dir=tsp_dir
  )
  return optimal


def _load_via_tsp_dir(config: ProblemConfig, tsp_dir: Path, _db: Path) -> float | None:
  _, optimal = load_problem_and_optimal(
    config, tsp_path_map={}, has_db=False, resolved_db_path=None, has_tsp_dir=True, resolved_tsp_dir=tsp_dir
  )
  return optimal


def _entry(problem_type: str, *, declare_type: bool, return_to_depot: bool | None) -> ProblemConfig:
  """Build a config entry; `declare_type=False` leaves `problem_type` unset (TSPLIB path-map fast path)."""
  return ProblemConfig(
    name=_INSTANCES[problem_type][0],
    optimal=None,
    size=_DIMENSION,
    problem_type=problem_type if declare_type else None,
    return_to_depot=return_to_depot,
  )


@pytest.mark.parametrize(
  "loader",
  [_load_via_path_map, _load_via_db, _load_via_tsp_dir],
  ids=["tsplib_path_map", "duckdb_loader", "tsp_dir_loader"],
)
@pytest.mark.parametrize("declare_type", [True, False], ids=["typed", "untyped"])
@pytest.mark.parametrize("problem_type", ["TSP", "ATSP"])
class TestOpenPathOptimum:
  """`return_to_depot=false` never carries a cycle optimum; the closed control does."""

  def test_open_path_has_no_optimum(
    self, loader: LoadFn, problem_type: str, declare_type: bool, solved_dir: Path, solved_db: Path
  ) -> None:
    config = _entry(problem_type, declare_type=declare_type, return_to_depot=False)
    assert config.has_constraint_overrides()
    assert loader(config, solved_dir, solved_db) is None

  def test_closed_control_gets_optimum(
    self, loader: LoadFn, problem_type: str, declare_type: bool, solved_dir: Path, solved_db: Path
  ) -> None:
    config = _entry(problem_type, declare_type=declare_type, return_to_depot=None)
    assert not config.has_constraint_overrides()
    assert loader(config, solved_dir, solved_db) == pytest.approx(_INSTANCES[problem_type][2])
