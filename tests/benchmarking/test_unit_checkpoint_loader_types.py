"""Checkpoint loading keys cells by `(problem, problem_type, algorithm)` and names stats files by type (`B3`, `B4`).

A twin instance (`eil51` stored as `TSP` and as `CVRP`) owns one cell per type; only a file that repeats a
full `(problem, type, algorithm)` key is a duplicate. `{problem}_stats.json` follows the checkpoint
suffix rule so a twin never overwrites its sibling's statistics (residual `BUG-123`).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from benchmarking.runner.checkpoint_io import (
  CheckpointManager,
  load_checkpoints_dir,
  load_checkpoints_with_sources,
)

if TYPE_CHECKING:
  from pathlib import Path


def _write(directory: Path, name: str, problem: str, algorithm: str, problem_type: str | None) -> None:
  payload: dict[str, Any] = {"problem_name": problem, "algorithm": algorithm}
  if problem_type is not None:
    payload["problem_type"] = problem_type
  (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def test_twins_keep_one_cell_per_problem_type(tmp_path: Path) -> None:
  """WHAT: `eil51` x `CPU` stored as TSP (no type field, legacy) and as CVRP.

  EXPECTED: both load; results group by type; sources map the 3-tuple key to each file.
  """
  _write(tmp_path, "eil51_CPU.json", "eil51", "CPU", None)
  _write(tmp_path, "eil51_CVRP_CPU.json", "eil51", "CPU", "CVRP")
  results, sources = load_checkpoints_with_sources(tmp_path)
  assert sorted(results) == ["CVRP", "TSP"]
  assert set(results["TSP"]["eil51"]) == {"CPU"}
  assert sources == {("eil51", "TSP", "CPU"): "eil51_CPU.json", ("eil51", "CVRP", "CPU"): "eil51_CVRP_CPU.json"}


def test_true_duplicates_still_fail_naming_both_files(tmp_path: Path) -> None:
  """WHAT: two files with the same `(problem, type, algorithm)`. EXPECTED: `ValueError` naming both."""
  _write(tmp_path, "a.json", "eil51", "CPU", "CVRP")
  _write(tmp_path, "b.json", "eil51", "CPU", "CVRP")
  with pytest.raises(ValueError, match=r"'a.json' and 'b.json' both claim problem 'eil51'"):
    load_checkpoints_with_sources(tmp_path)


def test_load_checkpoints_dir_selects_a_type_and_refuses_to_merge(tmp_path: Path) -> None:
  """WHAT: the flat loader on a mixed directory. EXPECTED: refuses without `problem_type`, selects with it."""
  _write(tmp_path, "eil51_CPU.json", "eil51", "CPU", "TSP")
  _write(tmp_path, "eil51_CVRP_CPU.json", "eil51", "CPU", "CVRP")
  with pytest.raises(ValueError, match=r"several problem types \['CVRP', 'TSP'\]"):
    load_checkpoints_dir(tmp_path)
  assert load_checkpoints_dir(tmp_path, problem_type="cvrp")["eil51"]["CPU"]["problem_type"] == "CVRP"


def test_problem_stats_path_follows_the_checkpoint_suffix_rule(tmp_path: Path) -> None:
  """WHAT: `get_problem_stats_path` for a twin instance (`BUG-123`).

  EXPECTED: VRP variants carry their type, every other type and `None` keep `{problem}_stats.json`,
  and the TSP and CVRP twins resolve to different files.
  """
  manager = CheckpointManager(tmp_path / "ckpt", tmp_path / "stats")
  assert manager.get_problem_stats_path("eil51").name == "eil51_stats.json"
  assert manager.get_problem_stats_path("eil51", "TSP").name == "eil51_stats.json"
  assert manager.get_problem_stats_path("eil51", "ATSP").name == "eil51_stats.json"
  assert manager.get_problem_stats_path("eil51", "cvrp").name == "eil51_CVRP_stats.json"
  assert manager.get_problem_stats_path("eil51", "OVRP").name == "eil51_OVRP_stats.json"
  assert manager.get_problem_stats_path("eil51", "TSP") != manager.get_problem_stats_path("eil51", "CVRP")
