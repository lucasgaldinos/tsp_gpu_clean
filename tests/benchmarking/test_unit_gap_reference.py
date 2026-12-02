"""Gap reference of the report: known optimum, else the best cost of the cohort (RPD) (`B2`).

A problem without optimum/BKS (every derived OVRP/DCVRP, custom `.tsp` files) measures its gap against
the best feasible cost any algorithm reached, labeled `RPD` and `gap_reference = "cohort_best"` in
Markdown, LaTeX, macros, console and the statistics JSON. `HCP` keeps an undefined gap and the
statistical tests never read the reference.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import pytest

from benchmarking.analysis.cohort import BenchmarkCohort
from benchmarking.analysis.gap_reference import cohort_best_cost, gap_label, resolve_gap_reference
from benchmarking.analysis.problem_statistics import analyze_problem
from benchmarking.reporting.console import log_problem_analysis
from cli.report import main as report_main

if TYPE_CHECKING:
  from pathlib import Path


def _entry(
  problem: str,
  algorithm: str,
  costs: list[float],
  *,
  optimal: float | None = None,
  problem_type: str = "OVRP",
  feasible: list[bool] | None = None,
) -> dict[str, Any]:
  """Checkpoint payload as the runner writes it; `mean_gap` exists only when an optimum was known."""
  n = len(costs)
  feas = feasible if feasible is not None else [True] * n
  ok = [c for c, f in zip(costs, feas, strict=True) if f]
  mean_cost = sum(ok) / len(ok) if ok else None
  gaps = [(c - optimal) / optimal * 100.0 for c in costs] if optimal is not None else None
  return {
    "problem_name": problem,
    "problem_size": 20,
    "problem_type": problem_type,
    "optimal_cost": optimal,
    "algorithm": algorithm,
    "backend": "CPU",
    "repetitions": n,
    "successful_runs": n,
    "timestamp": "2026-12-02T10:00:00",
    "max_generations_configured": 10,
    "mean_time": 1.0 if algorithm == "A" else 2.0,
    "std_time": 0.1,
    "mean_cost": mean_cost,
    "std_cost": 1.0,
    "best_cost": min(ok) if ok else None,
    "worst_cost": max(costs),
    "mean_gap": sum(gaps) / n if gaps else None,
    "std_gap": 0.5 if gaps else None,
    "best_gap": min(gaps) if gaps else None,
    "mean_generations": 5.0,
    "std_generations": 1.0,
    "raw_times": [1.0 + 0.1 * k for k in range(n)],
    "raw_costs": costs,
    "raw_gaps": gaps,
    "raw_is_feasible": feas,
    "feasible_runs": sum(feas),
    "feasibility_rate": 100.0 * sum(feas) / n,
    "raw_seeds": list(range(42, 42 + n)),
    "algorithm_config": {},
    "strategies": {},
  }


def test_cohort_best_is_the_minimum_feasible_cost_across_algorithms() -> None:
  """WHAT: reference = min over algorithms of the feasible runs (feasible-first order of Deb 2000).

  WHY: an infeasible tour is cheaper than a feasible one by construction (it skips the capacity), so it
  must never become the reference. EXPECTED: 100.0, not the infeasible 50.0; `None` with no feasible run.
  """
  results = {
    "A": _entry("p", "A", [120.0, 110.0, 130.0]),
    "B": _entry("p", "B", [50.0, 100.0, 90.0], feasible=[False, True, True]),
  }
  assert cohort_best_cost(results) == 90.0
  results["B"] = _entry("p", "B", [50.0, 40.0, 45.0], feasible=[False, False, False])
  assert cohort_best_cost(results) == 110.0
  only_infeasible = {"B": results["B"]}
  assert cohort_best_cost(only_infeasible) is None
  assert resolve_gap_reference(only_infeasible, None).cost is None


@pytest.mark.parametrize(
  ("optimal", "kind"),
  [(None, "cohort_best"), (100.0, "optimal")],
)
def test_resolve_gap_reference_prefers_the_known_optimum(optimal: float | None, kind: str) -> None:
  """WHAT: the optimum wins whenever it is known. EXPECTED: `optimal` with an optimum, else `cohort_best`."""
  results = {"A": _entry("p", "A", [120.0, 110.0, 130.0])}
  assert resolve_gap_reference(results, optimal).kind == kind


def test_a_stored_gap_without_a_catalogue_optimum_is_still_an_optimality_gap() -> None:
  """WHAT: checkpoints carry `mean_gap` but the optimum is missing from config. EXPECTED: kind `optimal`."""
  results = {"A": _entry("p", "A", [120.0, 110.0], optimal=100.0)}
  assert resolve_gap_reference(results, None).kind == "optimal"


def test_hcp_has_no_gap_reference() -> None:
  """WHAT: an HCP cohort (cost counts non-graph edges). EXPECTED: kind `none` and an undefined gap."""
  results = {
    "A": _entry("ring", "A", [0.0, 1.0], problem_type="HCP"),
    "B": _entry("ring", "B", [1.0, 2.0], problem_type="HCP"),
  }
  assert resolve_gap_reference(results, 5.0).kind == "none"
  cohort = BenchmarkCohort.from_results({"ring": results})
  assert cohort.reported_gap("ring", "A") is None


def test_reported_gap_is_the_rpd_but_the_statistical_metric_is_untouched() -> None:
  """WHAT: `reported_gap` vs `metric(..., "mean_gap")` on a cohort without optimum.

  WHY: the statistical tests read `metric`; changing it would alter Friedman/Wilcoxon inputs.
  EXPECTED: RPD 100*(mean-best)/best for display, `None` for the test metric, so `quality_metric_key`
  still falls back to `mean_cost`.
  """
  cohort = BenchmarkCohort.from_results(
    {"p": {"A": _entry("p", "A", [100.0, 110.0, 120.0]), "B": _entry("p", "B", [130.0, 140.0, 150.0])}}
  )
  assert cohort.reported_gap("p", "A") == pytest.approx((110.0 - 100.0) / 100.0 * 100.0)
  assert cohort.reported_gap("p", "B") == pytest.approx(40.0)
  assert cohort.metric("p", "A", "mean_gap") is None
  assert cohort.quality_metric_key() == "mean_cost"
  agg = cohort.summarize_algorithm("B")
  assert agg is not None
  assert agg.gap_reference == "cohort_best"
  assert agg.mean_gap == pytest.approx(40.0)


def test_gap_label_distinguishes_the_reference_kinds() -> None:
  """WHAT: header relabeling. EXPECTED: optimum keeps `Gap`, cohort best reads `RPD`, both read `Gap / RPD`."""
  assert gap_label("Gap (%)", {"optimal"}) == "Gap (%)"
  assert gap_label("Gap (%)", {"cohort_best"}) == "RPD (%)"
  assert gap_label("Mean Gap (%)", {"optimal", "cohort_best"}) == "Mean Gap / RPD (%)"
  assert gap_label("Std Gap", {"mixed"}) == "Std Gap / RPD"


def test_analyze_problem_rows_carry_the_rpd_and_the_reference(caplog: pytest.LogCaptureFixture) -> None:
  """WHAT: `analyze_problem(..., reference_cost=...)` without optimum. EXPECTED: RPD rows labeled `cohort_best`."""
  results = {"A": _entry("p", "A", [100.0, 110.0, 120.0]), "B": _entry("p", "B", [130.0, 140.0, 150.0])}
  analysis = analyze_problem("p", None, results, reference_cost=100.0)
  assert analysis.gap_reference == "cohort_best"
  assert analysis.reference_cost == 100.0
  assert [row.mean_gap for row in analysis.rows] == pytest.approx([10.0, 40.0])
  with caplog.at_level(logging.INFO):
    log_problem_analysis(analysis)
  assert "RPD (%)" in caplog.text
  assert "cohort best cost=100.0" in caplog.text
  with_optimum = analyze_problem("p", 100.0, results, reference_cost=90.0)
  assert with_optimum.gap_reference == "optimal"
  assert with_optimum.reference_cost is None


def _write(tmp_path: Path, payloads: dict[str, dict[str, Any]]) -> Path:
  ckpt = tmp_path / "checkpoints"
  ckpt.mkdir()
  for name, payload in payloads.items():
    (ckpt / name).write_text(json.dumps(payload), encoding="utf-8")
  return ckpt


def _report(ckpt: Path, out: Path) -> int:
  reports = ["markdown", "latex", "macros"]
  return report_main(["-i", str(ckpt), "-o", str(out), "--benchmark-name", "gap", "--reports", *reports])


def test_report_labels_rpd_in_every_output_when_no_optimum(tmp_path: Path) -> None:
  """WHAT: `tsp-report` on an OVRP cohort with no optimum (the derived-variant case).

  EXPECTED: Markdown and LaTeX read `RPD`, macros are `\\meanRpd*` (never `\\meanGap*`), the statistics
  JSON says `gap_reference == "cohort_best"` with the reference cost, and the gap values are RPDs.
  """
  ckpt = _write(
    tmp_path,
    {
      "p_OVRP_A.json": _entry("p", "A", [100.0, 110.0, 120.0]),
      "p_OVRP_B.json": _entry("p", "B", [130.0, 140.0, 150.0]),
    },
  )
  out = tmp_path / "out"
  assert _report(ckpt, out) == 0
  md = (out / "tables" / "gap.md").read_text(encoding="utf-8")
  assert "RPD (%)" in md
  assert "Mean RPD (%)" in md
  assert "Gap (%)" not in md
  assert "10.00" in md
  assert "not an optimality gap" in md
  tex = (out / "tables" / "gap.tex").read_text(encoding="utf-8")
  assert "RPD (\\%)" in tex
  assert "not an optimality gap" in tex
  macros = (out / "tables" / "benchmark_macros.tex").read_text(encoding="utf-8")
  assert "\\meanRpdA" in macros
  assert "\\meanGap" not in macros
  stats = json.loads((out / "problem_statistics" / "p_stats.json").read_text(encoding="utf-8"))
  assert stats["problem_info"]["gap_reference"] == "cohort_best"
  assert stats["problem_info"]["gap_reference_cost"] == 100.0
  assert stats["problem_info"]["optimal_cost"] is None
  assert stats["algorithms"]["A"]["mean_gap"] == pytest.approx(10.0)
  assert stats["algorithms"]["B"]["mean_gap"] == pytest.approx(40.0)


def test_report_with_known_optimum_has_no_rpd_labels(tmp_path: Path) -> None:
  """WHAT: the same cohort with a known optimum. EXPECTED: `Gap (%)`, `\\meanGap`, no `gap_reference` key."""
  ckpt = _write(
    tmp_path,
    {
      "p_OVRP_A.json": _entry("p", "A", [100.0, 110.0, 120.0], optimal=95.0),
      "p_OVRP_B.json": _entry("p", "B", [130.0, 140.0, 150.0], optimal=95.0),
    },
  )
  out = tmp_path / "out"
  assert _report(ckpt, out) == 0
  md = (out / "tables" / "gap.md").read_text(encoding="utf-8")
  assert "| Gap (%) |" in md
  assert "RPD" not in md
  assert "\\meanGapA" in (out / "tables" / "benchmark_macros.tex").read_text(encoding="utf-8")
  stats = json.loads((out / "problem_statistics" / "p_stats.json").read_text(encoding="utf-8"))
  assert "gap_reference" not in stats["problem_info"]


def test_report_marks_rpd_cells_when_optimum_and_cohort_best_mix(tmp_path: Path) -> None:
  """WHAT: problem `p` has an optimum, problem `q` has none. EXPECTED: `Gap / RPD (%)` header, `‡` only on `q`."""
  ckpt = _write(
    tmp_path,
    {
      "p_OVRP_A.json": _entry("p", "A", [100.0, 110.0, 120.0], optimal=95.0),
      "p_OVRP_B.json": _entry("p", "B", [130.0, 140.0, 150.0], optimal=95.0),
      "q_OVRP_A.json": _entry("q", "A", [200.0, 210.0, 220.0]),
      "q_OVRP_B.json": _entry("q", "B", [230.0, 240.0, 250.0]),
    },
  )
  out = tmp_path / "out"
  assert _report(ckpt, out) == 0
  md = (out / "tables" / "gap.md").read_text(encoding="utf-8")
  assert "| Gap / RPD (%) |" in md
  p_rows = [line for line in md.splitlines() if line.startswith("| p |")]
  q_rows = [line for line in md.splitlines() if line.startswith("| q |")]
  assert p_rows
  assert q_rows
  assert all("‡" not in line for line in p_rows)
  assert all("‡" in line for line in q_rows)
  assert "\\meanGapRpdA" in (out / "tables" / "benchmark_macros.tex").read_text(encoding="utf-8")
