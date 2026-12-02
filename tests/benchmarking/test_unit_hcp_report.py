"""Report side of `HCP` (`DP18-10`, Task 18.14): cycle rate instead of gap.

The cost of an `HCP` tour is the number of non-graph edges it uses, so a run found a Hamiltonian
cycle exactly when its final cost is 0. Everything is derived from the stored `raw_costs`; no
field is added to checkpoints or DuckDB. The gap is undefined for `HCP`, even when a config
supplies `optimal: 0` or a positive number.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from benchmarking.analysis.problem_statistics import analyze_problem
from benchmarking.runner.algorithm_runner import gap_reference_cost
from cli.report import main as report_main
from data_models.problem import Problem

if TYPE_CHECKING:
  from pathlib import Path

ALGORITHMS: tuple[str, ...] = ("CPU", "FullGPUModular")


def _entry(algorithm: str, costs: list[float], *, problem_type: str = "HCP") -> dict[str, Any]:
  """Checkpoint payload of the runner for an `HCP` instance (no stored optimum, no gap)."""
  n = len(costs)
  return {
    "problem_name": "ring8",
    "problem_size": 8,
    "problem_type": problem_type,
    "optimal_cost": None,
    "algorithm": algorithm,
    "backend": "CPU" if algorithm == "CPU" else "GPU",
    "repetitions": n,
    "successful_runs": n,
    "timestamp": "2026-12-02T10:00:00",
    "max_generations_configured": 100,
    "mean_time": 1.0,
    "std_time": 0.1,
    "mean_cost": sum(costs) / n,
    "std_cost": 0.5,
    "best_cost": min(costs),
    "worst_cost": max(costs),
    "mean_gap": None,
    "std_gap": None,
    "best_gap": None,
    "mean_generations": 50.0,
    "std_generations": 2.0,
    "raw_times": [1.0 + 0.1 * k for k in range(n)],
    "raw_costs": costs,
    "raw_gaps": None,
    "algorithm_config": {"population_size": 256},
    "strategies": {"local_search": "TwoOpt"},
  }


def _results(costs_by_alg: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
  return {alg: _entry(alg, costs) for alg, costs in costs_by_alg.items()}


@pytest.mark.parametrize("optimal", [None, 0.0, 5.0])
def test_analysis_reports_cycle_rate_and_no_gap(optimal: float | None) -> None:
  """WHAT: `analyze_problem` on `HCP` entries, with and without a configured optimum.

  WHY: `optimal: 0` made `_resolve_gap_mean` raise `KeyError` (no gap data and not `None`), and a positive
  optimum produced a spurious percentage over a count of missing edges.
  EXPECTED: no exception, every `mean_gap` is `None`, `cycle_rate` is the share of runs with final cost 0.
  """
  results = _results({"CPU": [0.0, 0.0, 1.0, 0.0], "FullGPUModular": [1.0, 2.0, 1.0, 1.0]})

  analysis = analyze_problem("ring8", optimal, results)

  rows = {row.algorithm: row for row in analysis.rows}
  assert analysis.optimal_cost is None
  assert all(row.mean_gap is None for row in rows.values())
  assert rows["CPU"].cycle_rate == pytest.approx(0.75)
  assert rows["FullGPUModular"].cycle_rate == pytest.approx(0.0)
  assert rows["CPU"].mean_cost == pytest.approx(0.25)


def test_non_hcp_rows_carry_no_cycle_rate() -> None:
  """WHAT: a plain `TSP` entry keeps `cycle_rate=None`. WHY: the metric is HCP-only and must not leak."""
  results = {alg: _entry(alg, [10.0, 11.0, 12.0], problem_type="TSP") for alg in ALGORITHMS}
  analysis = analyze_problem("ring8", None, results)
  assert all(row.cycle_rate is None for row in analysis.rows)


def test_gap_reference_is_undefined_for_hcp() -> None:
  """WHAT: the runner never derives a gap from an `HCP` optimum. EXPECTED: `None` for 0, positive and `None`."""
  matrix = np.ones((3, 3), dtype=np.int32) - np.eye(3, dtype=np.int32)
  hcp = Problem(name="k3", dimension=3, problem_type="HCP", edge_type="EXPLICIT", coordinates=None, distances=matrix)
  tsp = Problem(name="k3", dimension=3, problem_type="TSP", edge_type="EXPLICIT", coordinates=None, distances=matrix)
  assert [gap_reference_cost(hcp, v) for v in (None, 0.0, 7.0)] == [None, None, None]
  assert [gap_reference_cost(tsp, v) for v in (None, 0.0, 7.0)] == [None, 0.0, 7.0]


def _write_checkpoints(ckpt_dir: Path, costs_by_alg: dict[str, list[float]]) -> None:
  ckpt_dir.mkdir(parents=True)
  for alg, payload in _results(costs_by_alg).items():
    (ckpt_dir / f"ring8_{alg}.json").write_text(json.dumps(payload), encoding="utf-8")


def _run_report(tmp_path: Path, costs_by_alg: dict[str, list[float]], optimal: float | None) -> Path:
  ckpt_dir = tmp_path / "checkpoints"
  _write_checkpoints(ckpt_dir, costs_by_alg)
  config_dir = tmp_path / "cfg"
  config_dir.mkdir()
  (config_dir / "problems.json").write_text(
    json.dumps({"problems": [{"name": "ring8", "optimal": optimal, "size": 8, "problem_type": "HCP"}]}),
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
      "hcp",
      "--reports",
      "markdown",
    ]
  )
  assert exit_code == 0
  return out_dir


def test_report_rejects_a_zero_optimum_in_the_problem_catalogue(tmp_path: Path) -> None:
  """WHAT: `problems.json` declares `optimal: 0` for an `HCP` instance (the cost of a Hamiltonian cycle).

  WHY: a zero optimum is invalid for every problem type (`problems.schema.json` has `exclusiveMinimum: 0`);
  the HCP gap is undefined anyway, so the catalogue must say `null`.
  EXPECTED: the report exits with status 2 instead of silently accepting the value.
  """
  _write_checkpoints(tmp_path / "checkpoints", {"CPU": [0.0, 1.0], "FullGPUModular": [1.0, 1.0]})
  config_dir = tmp_path / "cfg"
  config_dir.mkdir()
  (config_dir / "problems.json").write_text(
    json.dumps({"problems": [{"name": "ring8", "optimal": 0, "size": 8, "problem_type": "HCP"}]}), encoding="utf-8"
  )
  exit_code = report_main(
    ["-i", str(tmp_path / "checkpoints"), "-o", str(tmp_path / "out"), "--config-dir", str(config_dir)]
  )
  assert exit_code == 2


def test_latex_table1_has_the_cycle_rate_column_for_hcp(tmp_path: Path) -> None:
  """WHAT: LaTeX Table 1 of an `HCP` cohort (Markdown already had the column).

  EXPECTED: the tabular has one more `r` column, the header names `Cycle rate` right after the gap, and
  every row carries its cycle rate (0.75 for CPU, 0.00 for FullGPUModular) with the same column count.
  """
  _write_checkpoints(tmp_path / "checkpoints", {"CPU": [0.0, 0.0, 1.0, 0.0], "FullGPUModular": [1.0, 2.0, 1.0, 1.0]})
  out_dir = tmp_path / "out"
  argv = ["-i", str(tmp_path / "checkpoints"), "-o", str(out_dir), "--benchmark-name", "hcp", "--reports", "latex"]
  assert report_main(argv) == 0
  tex = (out_dir / "tables" / "hcp.tex").read_text(encoding="utf-8")
  assert "\\begin{tabular}{llrrrrrr}" in tex
  header = next(line for line in tex.splitlines() if line.startswith("Problem & Algorithm"))
  cols = [c.strip() for c in header.rstrip("\\ ").split("&")]
  assert cols[cols.index("Gap (\\%)") + 1] == "Cycle rate"
  split_lines = ([c.strip() for c in line.rstrip("\\ ").split("&")] for line in tex.splitlines())
  rows = {cells[1]: cells for cells in split_lines if len(cells) == len(cols) and cells[1] in ALGORITHMS}
  assert set(rows) == set(ALGORITHMS)
  assert rows["CPU"][cols.index("Cycle rate")] == "0.75"
  assert rows["FullGPUModular"][cols.index("Cycle rate")] == "0.00"


@pytest.mark.parametrize("optimal", [None, 5.0])
def test_report_shows_cycle_rate_column_and_dashes_for_gap(tmp_path: Path, optimal: float | None) -> None:
  """WHAT: `tsp-report` on an `HCP` cohort. EXPECTED: stats JSON and Markdown carry the cycle rate; gap is a dash."""
  out_dir = _run_report(tmp_path, {"CPU": [0.0, 0.0, 1.0, 0.0], "FullGPUModular": [1.0, 2.0, 1.0, 1.0]}, optimal)

  stats = json.loads((out_dir / "problem_statistics" / "ring8_stats.json").read_text(encoding="utf-8"))
  assert stats["problem_info"]["optimal_cost"] is None
  assert {a: e["mean_gap"] for a, e in stats["algorithms"].items()} == dict.fromkeys(ALGORITHMS)
  assert stats["algorithms"]["CPU"]["cycle_rate"] == pytest.approx(0.75)
  assert stats["algorithms"]["FullGPUModular"]["cycle_rate"] == pytest.approx(0.0)

  text = (out_dir / "tables" / "hcp.md").read_text(encoding="utf-8")
  header = next(line for line in text.splitlines() if line.startswith("| Problem |"))
  cols = [c.strip() for c in header.strip("|").split("|")]
  assert "Cycle rate" in cols
  rows = {
    cells[1]: cells
    for cells in ([c.strip() for c in line.strip("|").split("|")] for line in text.splitlines())
    if cells[0] == "ring8"
  }
  assert rows["CPU"][cols.index("Gap (%)")] == "—"
  assert rows["CPU"][cols.index("Cycle rate")] == "0.75"
  assert rows["FullGPUModular"][cols.index("Cycle rate")] == "0.00"


def test_report_states_when_no_cycle_was_found(tmp_path: Path) -> None:
  """WHAT: every run of every algorithm ends above cost 0 (graph with a degree-1 vertex).

  EXPECTED: the Markdown says no Hamiltonian cycle was found for the instance, citing the best cost
  (the number of non-graph edges of the best tour).
  """
  out_dir = _run_report(tmp_path, {"CPU": [1.0, 2.0, 1.0], "FullGPUModular": [1.0, 1.0, 3.0]}, None)
  text = (out_dir / "tables" / "hcp.md").read_text(encoding="utf-8")
  assert "No Hamiltonian cycle found for ring8 (best cost 1" in text
