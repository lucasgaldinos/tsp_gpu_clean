"""`tsp-report` cohort integrity and the `--allow-unpaired-cohort` exception (`DP18-4`, Task 18.7).

The flag exempts ONLY divergent `raw_seeds` and run counts. A divergent `problem_type`, dimension
or optimum under one problem name is always an error, and `strict_lengths` is on by default.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from cli.report import build_parser
from cli.report import main as report_main

if TYPE_CHECKING:
  from pathlib import Path

  import pytest

ALGORITHMS: tuple[str, ...] = ("CPU", "FullGPUModular")


def _payload(
  algorithm: str,
  seeds: list[int],
  *,
  problem_type: str = "TSP",
  name: str = "eil51",
) -> dict[str, Any]:
  n = len(seeds)
  costs = [430.0 + k + (3.0 if algorithm == "CPU" else 0.0) for k in range(n)]
  return {
    "problem_name": name,
    "problem_size": 51,
    "problem_type": problem_type,
    "optimal_cost": 426.0,
    "algorithm": algorithm,
    "backend": "CPU" if algorithm == "CPU" else "GPU",
    "repetitions": n,
    "successful_runs": n,
    "timestamp": "2026-12-02T10:00:00",
    "max_generations_configured": 100,
    "mean_time": 1.0,
    "std_time": 0.1,
    "mean_cost": sum(costs) / n,
    "std_cost": 1.0,
    "best_cost": min(costs),
    "worst_cost": max(costs),
    "mean_gap": (sum(costs) / n - 426.0) / 426.0 * 100.0,
    "std_gap": 0.1,
    "best_gap": 0.5,
    "mean_generations": 50.0,
    "std_generations": 2.0,
    "raw_times": [1.0 + 0.01 * k for k in range(n)],
    "raw_costs": costs,
    "raw_gaps": [(c - 426.0) / 426.0 * 100.0 for c in costs],
    "raw_seeds": seeds,
    "algorithm_config": {"population_size": 256},
    "strategies": {"local_search": "TwoOpt"},
  }


def _write(ckpt_dir: Path, payloads: dict[str, dict[str, Any]]) -> None:
  ckpt_dir.mkdir(parents=True, exist_ok=True)
  for filename, payload in payloads.items():
    (ckpt_dir / filename).write_text(json.dumps(payload), encoding="utf-8")


def _pair(cpu_seeds: list[int], gpu_seeds: list[int]) -> dict[str, dict[str, Any]]:
  """Two checkpoints of `eil51`, one per algorithm, with the given seeds."""
  return {
    "eil51_CPU.json": _payload("CPU", cpu_seeds),
    "eil51_FullGPUModular.json": _payload("FullGPUModular", gpu_seeds),
  }


def _run(tmp_path: Path, extra: list[str] | None = None) -> int:
  return report_main(
    [
      "--checkpoints",
      str(tmp_path / "checkpoints"),
      "--output-dir",
      str(tmp_path / "out"),
      "--benchmark-name",
      "cohort",
      "--reports",
      "markdown",
      *(extra or []),
    ]
  )


def test_paired_checkpoints_still_report(tmp_path: Path) -> None:
  """WHAT: matched seeds and counts. EXPECTED: exit 0 and no unpaired note in the Markdown."""
  seeds = [42, 43, 44]
  _write(tmp_path / "checkpoints", {f"eil51_{a}.json": _payload(a, seeds) for a in ALGORITHMS})
  assert _run(tmp_path) == 0
  assert "unpaired" not in (tmp_path / "out" / "tables" / "cohort.md").read_text(encoding="utf-8").lower()


def test_divergent_seeds_fail_by_default_and_name_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
  """WHAT: A on seeds 42-44, B on seeds 1000-1002 (demonstration of `BUG-121`).

  EXPECTED: exit code 2, the error names both checkpoint files, and nothing is written.
  """
  _write(tmp_path / "checkpoints", _pair([42, 43, 44], [1000, 1001, 1002]))
  assert _run(tmp_path) == 2
  assert "eil51_CPU.json" in caplog.text
  assert "eil51_FullGPUModular.json" in caplog.text
  assert not (tmp_path / "out").exists()


def test_divergent_counts_fail_by_default(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
  """WHAT: 3 runs vs 2 runs (previously a truncation warning). EXPECTED: exit code 2 naming both files."""
  _write(tmp_path / "checkpoints", _pair([42, 43, 44], [42, 43]))
  assert _run(tmp_path) == 2
  assert "eil51_CPU.json" in caplog.text
  assert "eil51_FullGPUModular.json" in caplog.text


def test_flag_truncates_and_records_the_exception(tmp_path: Path) -> None:
  """WHAT: `--allow-unpaired-cohort` over 3 vs 2 runs with different seeds.

  EXPECTED: exit 0 (analysis truncates to the common prefix, as before) and the Markdown states
  that the exception was used and which checkpoints diverged.
  """
  _write(tmp_path / "checkpoints", _pair([42, 43, 44], [1000, 1001]))
  assert _run(tmp_path, ["--allow-unpaired-cohort"]) == 0
  text = (tmp_path / "out" / "tables" / "cohort.md").read_text(encoding="utf-8")
  assert "--allow-unpaired-cohort" in text
  assert "eil51_CPU.json" in text
  assert "eil51_FullGPUModular.json" in text


def _twin_payloads(seeds: list[int]) -> dict[str, dict[str, Any]]:
  """`eil51` stored as a `TSP` and as a `CVRP` instance (a twin), both solved by the same two algorithms."""
  files: dict[str, dict[str, Any]] = {}
  for algorithm in ALGORITHMS:
    files[f"eil51_{algorithm}.json"] = _payload(algorithm, seeds)
    files[f"eil51_CVRP_{algorithm}.json"] = _payload(algorithm, seeds, problem_type="CVRP")
  return files


def test_problem_types_are_reported_as_separate_cohorts(tmp_path: Path) -> None:
  """WHAT: `TSP` and `CVRP` twins of `eil51` (same problem name and algorithms) in one directory (`DP18-4`).

  WHY: the rank and paired tests need one task per cohort; the twins used to collide on
  `(problem, algorithm)` (`BUG-122`) and a mixed cohort was a hard error.
  EXPECTED: exit 0; one report per type with a `_<type>` suffix and no unsuffixed report; statistics
  files of both twins coexist (`BUG-123`); each report holds one row per algorithm, not four.
  """
  _write(tmp_path / "checkpoints", _twin_payloads([42, 43, 44]))
  assert _run(tmp_path) == 0
  tables = tmp_path / "out" / "tables"
  assert sorted(p.name for p in tables.glob("*.md")) == ["cohort_CVRP.md", "cohort_TSP.md"]
  stats = tmp_path / "out" / "problem_statistics"
  assert sorted(p.name for p in stats.glob("*.json")) == ["eil51_CVRP_stats.json", "eil51_stats.json"]
  for name in ("cohort_CVRP.md", "cohort_TSP.md"):
    assert (tables / name).read_text(encoding="utf-8").count("| eil51 |") == len(ALGORITHMS)


def test_single_type_directory_keeps_unsuffixed_names(tmp_path: Path) -> None:
  """WHAT: a directory with one problem type (here `CVRP`). EXPECTED: no `_<type>` suffix anywhere."""
  seeds = [42, 43, 44]
  _write(
    tmp_path / "checkpoints",
    {f"eil51_{a}.json": _payload(a, seeds, problem_type="CVRP") for a in ALGORITHMS},
  )
  assert _run(tmp_path) == 0
  assert (tmp_path / "out" / "tables" / "cohort.md").is_file()
  assert (tmp_path / "out" / "problem_statistics" / "eil51_stats.json").is_file()
  assert not list((tmp_path / "out" / "tables").glob("cohort_*"))


def test_divergent_seeds_inside_one_type_still_fail_when_other_types_exist(
  tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
  """WHAT: the `CVRP` twin has divergent seeds, the `TSP` twin is paired. EXPECTED: exit 2, nothing written."""
  files = _twin_payloads([42, 43, 44])
  files["eil51_CVRP_FullGPUModular.json"] = _payload("FullGPUModular", [1000, 1001, 1002], problem_type="CVRP")
  _write(tmp_path / "checkpoints", files)
  assert _run(tmp_path) == 2
  assert "eil51_CVRP_FullGPUModular.json" in caplog.text
  assert not (tmp_path / "out").exists()


def test_two_files_claiming_the_same_cell_fail(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
  """WHAT: `eil51_CPU.json` and `eil51_copy_CPU.json` both say `(eil51, TSP, CPU)`.

  WHY: `load_checkpoints_dir` used to keep the last file silently (`BUG-122`); the key is now
  `(problem, problem_type, algorithm)`, so only a true duplicate collides.
  EXPECTED: exit code 2 naming both files, flag or not.
  """
  seeds = [42, 43, 44]
  _write(
    tmp_path / "checkpoints",
    {
      "eil51_CPU.json": _payload("CPU", seeds),
      "eil51_copy_CPU.json": _payload("CPU", seeds),
      "eil51_FullGPUModular.json": _payload("FullGPUModular", seeds),
    },
  )
  assert _run(tmp_path, ["--allow-unpaired-cohort"]) == 2
  assert "eil51_CPU.json" in caplog.text
  assert "eil51_copy_CPU.json" in caplog.text


def test_help_states_exactly_what_the_flag_exempts() -> None:
  """WHAT: the `--help` text of the flag. EXPECTED: it names seeds and run counts and what stays an error."""
  help_text = " ".join(build_parser().format_help().split())
  assert "--allow-unpaired-cohort" in help_text
  assert "divergent seeds and run counts" in help_text
  assert "dimension and optimum under one problem name remain errors" in help_text
  assert "each type is reported as its own cohort" in help_text
