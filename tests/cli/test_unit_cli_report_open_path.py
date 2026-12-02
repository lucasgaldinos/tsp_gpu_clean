"""Pin the `tsp-report` behaviour for open-path runs (`return_to_depot=false`, Task 18.11).

The report path never looks an optimum up by instance name: it uses `ProblemConfig.optimal` from
`problems.json` or the `optimal_cost` stored in each checkpoint (`cohort.py::derive_problem_configs`,
`BenchmarkCohort.problem_optimal`). An open path therefore has an undefined gap whenever the runner
stored no reference, even when the instance name (here `berlin52`) has a well-known cycle optimum.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from cli.report import main as report_main

if TYPE_CHECKING:
  from pathlib import Path

_CYCLE_OPTIMUM_BERLIN52: float = 7542.0
_ALGORITHMS: tuple[str, ...] = ("CPU", "FullGPUModular")


def _write_open_path_checkpoints(ckpt_dir: Path) -> None:
  """Write `berlin52` checkpoints as the runner stores them for an open path: no stored optimum."""
  ckpt_dir.mkdir(parents=True)
  for idx, algorithm in enumerate(_ALGORITHMS):
    # Costs sit above the cycle optimum so a by-name lookup would yield a visible positive gap.
    costs = [7600.0 + 10.0 * idx + offset for offset in (-5.0, 0.0, 5.0)]
    payload: dict[str, Any] = {
      "problem_name": "berlin52",
      "problem_size": 52,
      "optimal_cost": None,
      "algorithm": algorithm,
      "backend": "CPU" if algorithm == "CPU" else "GPU",
      "repetitions": 3,
      "successful_runs": 3,
      "timestamp": "2026-12-01T10:00:00",
      "max_generations_configured": 100,
      "mean_time": 1.0 + idx,
      "std_time": 0.1,
      "mean_cost": sum(costs) / 3,
      "std_cost": 5.0,
      "best_cost": min(costs),
      "worst_cost": max(costs),
      "mean_gap": None,
      "std_gap": None,
      "best_gap": None,
      "mean_generations": 50.0,
      "std_generations": 2.0,
      "raw_times": [0.9 + idx, 1.0 + idx, 1.1 + idx],
      "raw_costs": costs,
      "raw_gaps": None,
      "algorithm_config": {"population_size": 256},
      "strategies": {"local_search": "TwoOpt"},
    }
    (ckpt_dir / f"berlin52_{algorithm}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_open_path_run_measures_rpd_from_cohort_best_never_the_cycle_optimum(tmp_path: Path) -> None:
  """WHAT: `tsp-report` on an open-path `berlin52` run with no stored optimum and `optimal: null` config.

  WHY: Comparing an open path against the TSPLIB cycle optimum 7542 would report a spurious
  ~1% gap; with no optimum the report measures the RPD from the best cost of the cohort instead
  (7595, the CPU minimum) and labels it so it is not read as an optimality gap.
  EXPECTED: statistics JSON keeps `optimal_cost` null, records `gap_reference == "cohort_best"` with its
  cost, every `mean_gap` is the RPD from 7595 (not from 7542), and the Markdown column reads `RPD (%)`.
  """
  ckpt_dir = tmp_path / "checkpoints"
  _write_open_path_checkpoints(ckpt_dir)
  config_dir = tmp_path / "cfg"
  config_dir.mkdir()
  (config_dir / "problems.json").write_text(
    json.dumps({"problems": [{"name": "berlin52", "optimal": None, "size": 52, "return_to_depot": False}]}),
    encoding="utf-8",
  )
  out_dir = tmp_path / "out"

  exit_code = report_main(
    [
      "--checkpoints",
      str(ckpt_dir),
      "--output-dir",
      str(out_dir),
      "--config-dir",
      str(config_dir),
      "--benchmark-name",
      "open_path",
      "--reports",
      "markdown",
    ]
  )

  assert exit_code == 0
  stats = json.loads((out_dir / "problem_statistics" / "berlin52_stats.json").read_text(encoding="utf-8"))
  assert stats["problem_info"]["optimal_cost"] is None
  assert stats["problem_info"]["gap_reference"] == "cohort_best"
  assert stats["problem_info"]["gap_reference_cost"] == pytest.approx(7595.0)
  gaps = {alg: entry["mean_gap"] for alg, entry in stats["algorithms"].items()}
  assert gaps["CPU"] == pytest.approx((7600.0 - 7595.0) / 7595.0 * 100.0)
  assert gaps["FullGPUModular"] == pytest.approx((7610.0 - 7595.0) / 7595.0 * 100.0)
  assert gaps["CPU"] != pytest.approx((7600.0 - _CYCLE_OPTIMUM_BERLIN52) / _CYCLE_OPTIMUM_BERLIN52 * 100.0)

  text = (out_dir / "tables" / "open_path.md").read_text(encoding="utf-8")
  assert "| RPD (%) |" in text
  rows = [line for line in text.splitlines() if line.startswith("| berlin52 |")]
  assert len(rows) == len(_ALGORITHMS)
  assert [[cell.strip() for cell in row.strip("|").split("|")][4] for row in rows] == ["0.07", "0.20"]
