"""Twin instances never share a checkpoint (`DP18-4`, `BUG-123`, Task 18.8).

`CheckpointManager.get_checkpoint_path` named every file `{problem}_{algorithm}.json`, so an instance
stored as both `TSP` and `CVRP` (a twin, e.g. `eil51`) run twice into one directory made the second
run find the first run's valid checkpoint and return it as its own. The fix names VRP checkpoints
`{problem}_{problem_type}_{algorithm}.json`, leaves plain TSP names alone (parity with existing
result directories), and makes the preflight compare the identity stored in the checkpoint.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import duckdb
import pytest

from benchmarking import run_comprehensive_benchmark
from benchmarking.runner.checkpoint_io import CheckpointManager
from benchmarking.runner.config_loader import load_algorithms_config
from benchmarking.runner.config_models import ProblemConfig

if TYPE_CHECKING:
  from pathlib import Path

_COORDS: list[list[float]] = [[0, 0], [1, 5], [2, 1], [5, 5], [6, 2], [3, 8], [8, 8]]


@pytest.fixture
def twin_db(tmp_path: Path) -> Path:
  """DuckDB with one instance name, `twin7`, stored as both `TSP` and `CVRP` (7 nodes)."""
  path = tmp_path / "twin.duckdb"
  conn = duckdb.connect(str(path))
  conn.execute(
    """
    CREATE TABLE problems (
      id INTEGER PRIMARY KEY, name VARCHAR NOT NULL, type VARCHAR NOT NULL,
      has_solution BOOLEAN NOT NULL DEFAULT false, UNIQUE (name, type)
    );
    CREATE TABLE tsp_problems (
      problem_id INTEGER PRIMARY KEY, dimension INTEGER NOT NULL, comment VARCHAR, edge_weight_type VARCHAR NOT NULL,
      edge_weight_format VARCHAR, tsplib_name VARCHAR, coords DOUBLE[][], display_coords DOUBLE[][]
    );
    CREATE TABLE cvrp_problems (
      problem_id INTEGER PRIMARY KEY, dimension INTEGER NOT NULL, capacity INTEGER NOT NULL, comment VARCHAR,
      edge_weight_type VARCHAR NOT NULL, edge_weight_format VARCHAR, tsplib_name VARCHAR, coords DOUBLE[][],
      display_coords DOUBLE[][], max_distance DOUBLE, vehicles INTEGER, service_time DOUBLE,
      demands INTEGER[], depots INTEGER[]
    );
    CREATE TABLE file_tracking (
      id INTEGER PRIMARY KEY, file_path VARCHAR UNIQUE NOT NULL, problem_id INTEGER, checksum VARCHAR
    );
    INSERT INTO problems VALUES (1, 'twin7', 'TSP', false), (2, 'twin7', 'CVRP', false);
    """
  )
  conn.execute(
    "INSERT INTO tsp_problems VALUES (1, 7, NULL, 'EUC_2D', NULL, 'twin7', ?, NULL)",
    [_COORDS],
  )
  conn.execute(
    "INSERT INTO cvrp_problems VALUES (2, 7, 10, NULL, 'EUC_2D', NULL, 'twin7', ?, NULL, NULL, NULL, NULL, ?, [0])",
    [_COORDS, [0, 3, 3, 3, 3, 3, 3]],
  )
  conn.close()
  return path


def _run(config_dir: Path, output_dir: Path, db_path: Path, problem_type: str) -> dict[str, dict[str, dict[str, Any]]]:
  return run_comprehensive_benchmark(
    config_dir=config_dir,
    output_dir=output_dir,
    db_path=db_path,
    problem_configs=[ProblemConfig(name="twin7", optimal=None, size=7, problem_type=problem_type)],
    algorithms=["CPU"],
    repetitions=1,
    max_generations=3,
    benchmark_name="twin",
  )


def test_tsp_then_cvrp_in_one_directory_keep_separate_checkpoints(
  fixture_config_dir: Path, twin_db: Path, tmp_path: Path
) -> None:
  """WHAT: run `twin7` as `TSP`, then as `CVRP`, into the same output directory.

  WHY: before the fix the second run returned the `TSP` checkpoint as its own result (`BUG-123`).
  EXPECTED: the `CVRP` run reports `problem_type == "CVRP"` and two files exist, the plain TSP name unchanged.
  """
  out = tmp_path / "out"
  tsp = _run(fixture_config_dir, out, twin_db, "TSP")
  cvrp = _run(fixture_config_dir, out, twin_db, "CVRP")

  assert tsp["twin7"]["CPU"]["problem_type"] == "TSP"
  assert cvrp["twin7"]["CPU"]["problem_type"] == "CVRP"
  names = sorted(p.name for p in (out / "checkpoints").glob("*.json"))
  assert names == ["twin7_CPU.json", "twin7_CVRP_CPU.json"]
  stored = {n: json.loads((out / "checkpoints" / n).read_text(encoding="utf-8")) for n in names}
  assert stored["twin7_CPU.json"]["problem_type"] == "TSP"
  assert stored["twin7_CVRP_CPU.json"]["problem_type"] == "CVRP"


@pytest.mark.parametrize(
  ("problem_type", "expected"),
  [
    (None, "eil51_CPU.json"),
    ("TSP", "eil51_CPU.json"),
    ("ATSP", "eil51_CPU.json"),
    ("HCP", "eil51_CPU.json"),
    ("CVRP", "eil51_CVRP_CPU.json"),
    ("OVRP", "eil51_OVRP_CPU.json"),
    ("DCVRP", "eil51_DCVRP_CPU.json"),
  ],
)
def test_only_vrp_checkpoint_names_carry_the_problem_type(
  tmp_path: Path, problem_type: str | None, expected: str
) -> None:
  """WHAT: `get_checkpoint_path` per problem type. EXPECTED: plain TSP names stay as they were (results parity)."""
  manager = CheckpointManager(tmp_path / "checkpoints", tmp_path / "stats")
  assert manager.get_checkpoint_path("eil51", "CPU", problem_type) == tmp_path / "checkpoints" / expected


def test_preflight_rejects_a_checkpoint_stored_for_another_problem_identity(
  fixture_config_dir: Path, twin_db: Path, tmp_path: Path
) -> None:
  """WHAT: a `twin7_CPU.json` whose stored `problem_type` is `CVRP` (written by a pre-fix run) meets a `TSP` config.

  EXPECTED: preflight errors naming the file, the stored value and the expected one; a size mismatch too.
  """
  from benchmarking.runner.checkpoint_validation import validate_existing_checkpoints

  out = tmp_path / "out"
  _run(fixture_config_dir, out, twin_db, "TSP")
  path = out / "checkpoints" / "twin7_CPU.json"
  payload = json.loads(path.read_text(encoding="utf-8"))
  ga_params, algo_configs = load_algorithms_config(fixture_config_dir)
  config = ProblemConfig(name="twin7", optimal=None, size=7, problem_type="TSP")

  assert validate_existing_checkpoints(out / "checkpoints", [config], ["CPU"], algo_configs, ga_params) == []

  payload["problem_type"] = "CVRP"
  path.write_text(json.dumps(payload), encoding="utf-8")
  errors = validate_existing_checkpoints(out / "checkpoints", [config], ["CPU"], algo_configs, ga_params)
  assert any("twin7_CPU.json" in e and "problem_type" in e and "'CVRP'" in e and "'TSP'" in e for e in errors), errors

  payload["problem_type"] = "TSP"
  payload["problem_size"] = 8
  path.write_text(json.dumps(payload), encoding="utf-8")
  errors = validate_existing_checkpoints(out / "checkpoints", [config], ["CPU"], algo_configs, ga_params)
  assert any("twin7_CPU.json" in e and "problem_size" in e for e in errors), errors
