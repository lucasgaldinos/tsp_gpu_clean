"""Checkpoint I/O facade for the modular benchmark runner.

Provides atomic checkpoint persistence, directory loading, corruption quarantine,
and ``CheckpointManager``, while re-exporting validation helpers from
``checkpoint_validation`` and statistics persistence from ``checkpoint_stats``.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from benchmarking.runner.checkpoint_stats import (
  numpy_to_json_converter,
  save_problem_statistics,
)
from benchmarking.runner.checkpoint_validation import (
  REQUIRED_MODULAR_CHECKPOINT_KEYS,
  _config_values_match,
  _resolve_expected_reps,
  _validate_checkpoint_arrays,
  _validate_single_checkpoint_compatibility,
  can_resume_checkpoint,
  checkpoint_filename,
  get_remaining_repetitions,
  is_valid_checkpoint,
  validate_existing_checkpoints,
)

if TYPE_CHECKING:
  from collections.abc import Mapping

  from benchmarking.runner.config_loader import AlgorithmConfig


class CheckpointManager:
  """Manages checkpoint directory structure and file paths."""

  def __init__(
    self,
    checkpoint_dir: str | Path,
    problem_stats_dir: str | Path,
  ) -> None:
    """Initialize checkpoint manager with directory paths."""
    self.checkpoint_dir = Path(checkpoint_dir)
    self.problem_stats_dir = Path(problem_stats_dir)
    self.ensure_directories()

  def ensure_directories(self) -> None:
    """Create checkpoint directories if they don't exist."""
    self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    self.problem_stats_dir.mkdir(parents=True, exist_ok=True)
    logging.debug(f"Checkpoint directories ensured: {self.checkpoint_dir}, {self.problem_stats_dir}")

  def get_checkpoint_path(self, problem_name: str, algorithm_name: str, problem_type: str | None = None) -> Path:
    """Get checkpoint file path for a ``(problem, algorithm)`` pair.

    VRP variants add ``problem_type`` to the name (``checkpoint_filename``) so twin instances never share
    a file; plain ``TSP`` names are unchanged (`BUG-123`).
    """
    return self.checkpoint_dir / checkpoint_filename(problem_name, algorithm_name, problem_type)

  def get_problem_stats_path(self, problem_name: str, problem_type: str | None = None) -> Path:
    """Get the statistics file path of a problem.

    Follows the checkpoint rule (``checkpoint_filename``): a VRP variant adds its ``problem_type``
    (``eil51_CVRP_stats.json``) so the twin of a ``TSP`` instance never overwrites its statistics;
    every other type keeps ``{problem}_stats.json`` (`BUG-123`).
    """
    return self.problem_stats_dir / checkpoint_filename(problem_name, "stats", problem_type)

  def is_valid_checkpoint(
    self,
    problem_name: str,
    algorithm_name: str,
    expected_reps: int | None = None,
    problem_type: str | None = None,
  ) -> bool:
    """Validate checkpoint file integrity and completeness."""
    filepath = self.get_checkpoint_path(problem_name, algorithm_name, problem_type)
    return is_valid_checkpoint(filepath, expected_reps)

  def can_resume_checkpoint(
    self,
    problem_name: str,
    algorithm_name: str,
    expected_reps: int | None = None,
    problem_type: str | None = None,
  ) -> bool:
    """Check if checkpoint exists and can be extended with more repetitions."""
    filepath = self.get_checkpoint_path(problem_name, algorithm_name, problem_type)
    return can_resume_checkpoint(filepath, expected_reps)

  def get_remaining_repetitions(
    self,
    problem_name: str,
    algorithm_name: str,
    expected_reps: int = 30,
    problem_type: str | None = None,
  ) -> int:
    """Get number of additional repetitions needed to reach target."""
    filepath = self.get_checkpoint_path(problem_name, algorithm_name, problem_type)
    return get_remaining_repetitions(filepath, expected_reps)

  def count_completed_checkpoints(
    self,
    problems: list[dict[str, Any]],
    algorithms: list[str],
    expected_reps: int = 30,
    cpu_size_threshold: int | None = None,
    algorithm_configs: Mapping[str, AlgorithmConfig] | None = None,
  ) -> tuple[int, int]:
    """Count how many checkpoints already exist."""
    completed = 0
    total = 0

    for problem in problems:
      problem_name = problem["name"]
      problem_size = problem["size"]

      if cpu_size_threshold is None or problem_size <= cpu_size_threshold:
        problem_algorithms = algorithms
      elif algorithm_configs is not None:
        problem_algorithms = [a for a in algorithms if a in algorithm_configs and algorithm_configs[a].use_gpu]
      else:
        problem_algorithms = [a for a in algorithms if not a.upper().startswith("CPU")]

      for algo in problem_algorithms:
        total += 1
        if self.is_valid_checkpoint(problem_name, algo, expected_reps, problem.get("problem_type")):
          completed += 1

    return completed, total


def save_checkpoint(filepath: Path, results: dict[str, Any], atomic: bool = True) -> None:
  """Save checkpoint to JSON file."""
  if atomic:
    save_checkpoint_atomic(filepath, results)
  else:
    with open(filepath, "w") as f:
      json.dump(results, f, indent=2, default=numpy_to_json_converter)
    logging.info(f"    ✓ Checkpoint saved: {filepath.name}")


def save_checkpoint_atomic(filepath: Path, results: dict[str, Any]) -> None:
  """Save checkpoint using atomic write (temp file + rename)."""
  temp_fd, temp_path = tempfile.mkstemp(dir=filepath.parent, prefix=f".tmp_{filepath.stem}_", suffix=".json")

  try:
    with os.fdopen(temp_fd, "w") as f:
      json.dump(results, f, indent=2, default=numpy_to_json_converter)
      f.flush()
      os.fsync(f.fileno())

    os.replace(temp_path, filepath)
    logging.info(f"    ✓ Checkpoint saved: {filepath.name}")

  except Exception as e:
    try:
      os.unlink(temp_path)
    except Exception as cleanup_error:
      logging.warning(f"Failed to remove temp checkpoint file {temp_path}: {cleanup_error}")
    raise RuntimeError(f"Failed to save checkpoint: {e}") from e


def load_checkpoint(filepath: Path) -> dict[str, Any]:
  """Load results from checkpoint file."""
  with open(filepath) as f:
    return cast("dict[str, Any]", json.load(f))


def checkpoint_problem_type(payload: Mapping[str, Any]) -> str:
  """``problem_type`` stored in a checkpoint payload, upper-cased; ``TSP`` when absent (older checkpoints)."""
  raw = payload.get("problem_type")
  return raw.upper().strip() if isinstance(raw, str) and raw.strip() else "TSP"


def load_checkpoints_with_sources(
  checkpoint_dir: Path | str,
) -> tuple[dict[str, dict[str, dict[str, dict[str, Any]]]], dict[tuple[str, str, str], str]]:
  """Load checkpoints (read-only), grouped by ``problem_type``, remembering each cell's file.

  A cell is ``(problem, problem_type, algorithm)``: an instance stored as both ``TSP`` and ``CVRP`` (a
  twin) owns one cell per type instead of one silently replacing the other (`BUG-122`, `DP18-4`). The
  ``sources`` map lets cohort validation name the checkpoint files in its errors.

  Returns:
      ``(results, sources)`` with ``results[problem_type][problem][algorithm] -> payload`` and
      ``sources[(problem, problem_type, algorithm)] -> file name``.

  Raises:
      FileNotFoundError: When ``checkpoint_dir`` does not exist.
      ValueError: When two files claim the same ``(problem, problem_type, algorithm)`` cell.
  """
  ckpt_path = Path(checkpoint_dir)
  if not ckpt_path.is_dir():
    raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_path}")

  if not any(ckpt_path.glob("*.json")) and (ckpt_path / "checkpoints").is_dir():
    ckpt_path = ckpt_path / "checkpoints"

  by_type: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
  sources: dict[tuple[str, str, str], str] = {}
  for json_file in sorted(ckpt_path.glob("*.json")):
    try:
      with json_file.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
      logging.warning("Skipping unreadable checkpoint %s: %s", json_file.name, exc)
      continue

    if not isinstance(payload, dict):
      continue
    problem_name = payload.get("problem_name")
    algorithm = payload.get("algorithm")
    if not isinstance(problem_name, str) or not isinstance(algorithm, str):
      continue

    problem_type = checkpoint_problem_type(payload)
    key = (problem_name, problem_type, algorithm)
    if key in sources:
      raise ValueError(
        f"Checkpoints {sources[key]!r} and {json_file.name!r} both claim problem {problem_name!r} "
        f"(type {problem_type}) with algorithm {algorithm!r}; they cannot share one cohort cell."
      )
    sources[key] = json_file.name
    by_type.setdefault(problem_type, {}).setdefault(problem_name, {})[algorithm] = payload

  return by_type, sources


def load_checkpoints_dir(
  checkpoint_dir: Path | str,
  problem_type: str | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
  """Load the checkpoints of ``checkpoint_dir`` of one problem type as ``problem -> algorithm -> payload``.

  ``problem_type=None`` requires a single-type directory; a mixed one raises instead of merging
  twin instances into one ``problem -> algorithm`` map.
  """
  by_type, _ = load_checkpoints_with_sources(checkpoint_dir)
  if problem_type is not None:
    return by_type.get(problem_type.upper().strip(), {})
  if len(by_type) > 1:
    raise ValueError(
      f"Checkpoint directory {checkpoint_dir} holds several problem types {sorted(by_type)}; "
      "pass problem_type to select one."
    )
  return next(iter(by_type.values()), {})


def quarantine_checkpoint(filepath: Path, timestamp: int | None = None) -> Path:
  """Quarantine a corrupted checkpoint by renaming it to ``<path>.corrupt.<timestamp>.bak``."""
  ts: int = int(time.time()) if timestamp is None else timestamp
  quarantine_path = filepath.with_name(f"{filepath.name}.corrupt.{ts}.bak")
  try:
    filepath.rename(quarantine_path)
  except OSError as e:
    logging.error(f"Failed to quarantine corrupt checkpoint {filepath} to {quarantine_path}: {e}")
  return quarantine_path


def ensure_checkpoint_dirs(
  checkpoint_dir: str | Path,
  problem_stats_dir: str | Path,
) -> tuple[Path, Path]:
  """Create checkpoint directories if they don't exist."""
  checkpoint_path = Path(checkpoint_dir)
  stats_path = Path(problem_stats_dir)
  checkpoint_path.mkdir(parents=True, exist_ok=True)
  stats_path.mkdir(parents=True, exist_ok=True)
  return checkpoint_path, stats_path


__all__ = [
  "REQUIRED_MODULAR_CHECKPOINT_KEYS",
  "CheckpointManager",
  "_config_values_match",
  "_resolve_expected_reps",
  "_validate_checkpoint_arrays",
  "_validate_single_checkpoint_compatibility",
  "can_resume_checkpoint",
  "checkpoint_filename",
  "checkpoint_problem_type",
  "ensure_checkpoint_dirs",
  "get_remaining_repetitions",
  "is_valid_checkpoint",
  "load_checkpoint",
  "load_checkpoints_dir",
  "load_checkpoints_with_sources",
  "numpy_to_json_converter",
  "quarantine_checkpoint",
  "save_checkpoint",
  "save_checkpoint_atomic",
  "save_problem_statistics",
  "validate_existing_checkpoints",
]
